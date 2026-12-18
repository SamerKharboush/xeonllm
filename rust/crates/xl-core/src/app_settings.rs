// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! v0.3's own settings file (`settings.json` in the data folder). It starts from safe defaults; the 0.2 settings
//! come in only through an explicit import, and nothing here writes outside the v0.3 folder.

use crate::paths;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub schema_version: u32,
    /// An engine the user picked; `None` uses `XL_ENGINE_PATH` or the bundled one.
    pub engine_path: Option<PathBuf>,
    pub port: u16,
    pub ctx: i64,
    pub model_dirs: Vec<PathBuf>,
    pub selected_model: Option<PathBuf>,
    pub multi_gpu: bool,
    /// Fields a newer build wrote, kept on save.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

impl Default for AppSettings {
    fn default() -> Self {
        let models = paths::home().join("models");
        AppSettings {
            schema_version: SCHEMA_VERSION,
            engine_path: None,
            port: paths::DEFAULT_PORT,
            ctx: 4096,
            model_dirs: if models.is_dir() { vec![models] } else { vec![] },
            selected_model: None,
            multi_gpu: false,
            extra: Default::default(),
        }
    }
}

#[derive(Debug)]
pub enum SaveError {
    Forbidden(paths::ForbiddenPath),
    Io(std::io::Error),
}

impl std::fmt::Display for SaveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SaveError::Forbidden(p) => p.fmt(f),
            SaveError::Io(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for SaveError {}

impl AppSettings {
    /// The settings in `dir`, or the defaults when there are none or they cannot be read.
    pub fn load(dir: &Path) -> AppSettings {
        std::fs::read(paths::settings_file(dir))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    /// Writes atomically (temporary file, then rename), after the 0.2 guard.
    pub fn save(&self, dir: &Path) -> Result<(), SaveError> {
        let file = paths::settings_file(dir);
        paths::guard_write(&file).map_err(SaveError::Forbidden)?;
        std::fs::create_dir_all(dir).map_err(SaveError::Io)?;
        let tmp = dir.join(".settings.json.tmp");
        let mut bytes = serde_json::to_vec_pretty(self).expect("serialisable");
        bytes.push(b'\n');
        std::fs::write(&tmp, bytes).map_err(SaveError::Io)?;
        std::fs::rename(&tmp, &file).map_err(SaveError::Io)
    }

    /// The engine to launch: the picked one, then `XL_ENGINE_PATH`, then the bundle's own. Never the 0.2 app's.
    pub fn resolve_engine(&self) -> Option<PathBuf> {
        let bundled = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().and_then(Path::parent).map(|contents| contents.join("Resources/bin/llama-server")));
        let env = std::env::var_os("XL_ENGINE_PATH").filter(|v| !v.is_empty()).map(PathBuf::from);
        [self.engine_path.clone(), env, bundled].into_iter().flatten().find(|p| p.is_file())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_and_keeps_unknown_fields() {
        let d = std::env::temp_dir().join(format!("xl-appsettings-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        assert_eq!(AppSettings::load(&d).port, 8081);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(paths::settings_file(&d), r#"{"schema_version":1,"port":9000,"future":{"x":1}}"#).unwrap();
        let mut s = AppSettings::load(&d);
        assert_eq!((s.port, s.ctx), (9000, 4096));
        s.ctx = 8192;
        s.save(&d).unwrap();
        let again = AppSettings::load(&d);
        assert_eq!(again.ctx, 8192);
        assert_eq!(again.extra["future"]["x"], 1);
    }

    #[test]
    fn refuses_the_legacy_folder() {
        let d = PathBuf::from("/nonexistent/Library/Application Support/XeonLLM");
        assert!(matches!(AppSettings::default().save(&d), Err(SaveError::Forbidden(_))));
    }
}
