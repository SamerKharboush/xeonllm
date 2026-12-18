// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! Where v0.3 keeps its files, and the guard that keeps it out of the 0.2 app's.
//!
//! v0.3 has no defaults domain: everything lives under `Application Support/XeonLLM-v0.3/`
//! (`settings.json`, `logs/`, `run/`, `cache/`). The 0.2 app's folder (`Application Support/XeonLLM`) and its
//! defaults domain (`dev.xeonllm.app`) may be read for an explicit import, never written.

use std::path::{Component, Path, PathBuf};

pub const DATA_FOLDER: &str = "XeonLLM-v0.3";
pub const LEGACY_FOLDER: &str = "XeonLLM";
pub const LEGACY_DOMAIN: &str = "dev.xeonllm.app";
pub const DEFAULT_PORT: u16 = 8081;

/// The data directory: `XL_DATA_DIR` when set (tests, the GPU queue script), else Application Support.
pub fn data_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("XL_DATA_DIR").filter(|d| !d.is_empty()) {
        return PathBuf::from(d);
    }
    home().join("Library/Application Support").join(DATA_FOLDER)
}

pub fn home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/"))
}

pub fn settings_file(dir: &Path) -> PathBuf {
    dir.join("settings.json")
}
pub fn logs_dir(dir: &Path) -> PathBuf {
    dir.join("logs")
}
pub fn run_dir(dir: &Path) -> PathBuf {
    dir.join("run")
}
pub fn cache_dir(dir: &Path) -> PathBuf {
    dir.join("cache")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForbiddenPath(pub PathBuf);

impl std::fmt::Display for ForbiddenPath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "refusing to write to the 0.2 app's data: {}", self.0.display())
    }
}

impl std::error::Error for ForbiddenPath {}

/// Refuses any path at or under `Application Support/XeonLLM`, or naming the 0.2 defaults domain. Components are
/// compared, not string prefixes, so the sibling `XeonLLM-v0.3` passes.
pub fn guard_write(path: &Path) -> Result<(), ForbiddenPath> {
    let parts: Vec<String> = path
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect();
    let forbidden = parts.iter().any(|p| p.contains(LEGACY_DOMAIN))
        || parts.windows(2).any(|w| w[0] == "Application Support" && w[1] == LEGACY_FOLDER);
    if forbidden { Err(ForbiddenPath(path.to_path_buf())) } else { Ok(()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guards_the_legacy_folder_and_domain() {
        let as_ = "/Users/u/Library/Application Support";
        assert!(guard_write(Path::new(&format!("{as_}/XeonLLM"))).is_err());
        assert!(guard_write(Path::new(&format!("{as_}/XeonLLM/plans/plan-1.json"))).is_err());
        assert!(guard_write(Path::new("/Users/u/Library/Preferences/dev.xeonllm.app.plist")).is_err());
        assert!(guard_write(Path::new(&format!("{as_}/XeonLLM-v0.3/settings.json"))).is_ok());
        assert!(guard_write(Path::new(&format!("{as_}/XeonLLMx"))).is_ok());
        assert!(guard_write(Path::new("/tmp/x/settings.json")).is_ok());
    }
}
