// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! Turns the app's settings and the chosen model into an engine launch.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use xl_core::app_settings::AppSettings;
use xl_core::hardware::HardwareInfo;
use xl_core::models::{self, LocalModel, Verdict};
use xl_core::paths;
use xl_core::server::{FixedKey, LaunchContext, ModelPrefs, NoTools, ServerSettings};
use xl_core::session::LaunchRequest;
use xl_engine::process::LaunchSpec;

/// The usual install locations the 0.2 app merged into a Finder-launched app's minimal PATH.
const EXTRA_PATH: [&str; 4] = ["/usr/local/bin", "/opt/homebrew/bin", "/usr/bin", "/bin"];

fn merged_path(inherited: Option<&String>) -> String {
    let mut parts: Vec<String> = inherited.map(|p| p.split(':').map(str::to_owned).collect()).unwrap_or_default();
    for p in EXTRA_PATH {
        if !parts.iter().any(|x| x == p) {
            parts.push(p.into());
        }
    }
    parts.retain(|p| !p.is_empty());
    parts.join(":")
}

pub fn devices(settings: &AppSettings, hw: &HardwareInfo) -> i64 {
    let cards = hw.gpus.iter().filter(|g| !g.is_integrated).count() as i64;
    if settings.multi_gpu && cards >= 2 { cards } else { 1 }
}

pub fn request(settings: &AppSettings, hw: &HardwareInfo, model: &LocalModel, data_dir: &Path) -> LaunchRequest<Option<LaunchSpec>> {
    let engine = settings.resolve_engine();
    let fit = models::fit(model, hw, settings.ctx, devices(settings, hw));
    let fit_allowed = !matches!(fit.verdict, Verdict::Unsafe | Verdict::TooBig);
    let inherited: BTreeMap<String, String> = std::env::vars().collect();
    let ctx = LaunchContext {
        hardware: hw.clone(),
        excluded_cards: Default::default(),
        vram: vec![],
        peer_bridge_override: None,
        apple_silicon: std::env::consts::ARCH == "aarch64",
        app_version: env!("CARGO_PKG_VERSION").into(),
        merged_path: merged_path(inherited.get("PATH")),
        inherited_env: inherited,
        chat_ui_args: vec![],
        prefs: ModelPrefs::default(),
        keychain: Box::new(FixedKey(String::new())),
        tools: Box::new(NoTools),
        app_support: data_dir.to_path_buf(),
    };
    let mut s = ServerSettings {
        server_binary: engine.as_ref().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
        model_path: model.path.to_string_lossy().into_owned(),
        port: settings.port as i64,
        ctx: settings.ctx,
        threads: hw.physical_cores.max(1),
        multi_gpu: settings.multi_gpu,
        ..Default::default()
    };
    s.placement = s.resolve_placement(&ctx);
    let payload = engine.map(|binary| LaunchSpec {
        binary,
        args: s.arguments(&ctx),
        env: s.environment(&ctx),
        port: settings.port,
        working_dir: None,
        pidfile: Some(pidfile(data_dir)),
        tail_lines: 200,
    });
    LaunchRequest { port: settings.port, has_engine: payload.is_some(), fit_allowed, payload }
}

pub fn pidfile(data_dir: &Path) -> PathBuf {
    paths::run_dir(data_dir).join("engines.pid")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_keeps_the_inherited_order_and_adds_the_install_locations() {
        assert_eq!(merged_path(Some(&"/a:/usr/bin".to_string())), "/a:/usr/bin:/usr/local/bin:/opt/homebrew/bin:/bin");
        assert_eq!(merged_path(None), "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin");
    }
}
