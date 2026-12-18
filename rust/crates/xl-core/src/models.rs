// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! The local model list: GGUF files in the model folders, one entry per model (shards grouped, projectors and
//! drafts left out), each with its name, size, header facts and a fit verdict for this machine.
//!
//! The verdict enforces the measured panic limits of the D700 Mac Pro: weights over a card's VRAM less 0.1 GB on
//! one card (5.9 GB on a D700), or over the cards' sum of that (11.8 GB on the pair), took the machine down. Such
//! a placement is `Unsafe`, and the app refuses to launch it rather than warning.

use crate::catalog;
use crate::gguf;
use crate::hardware::{estimator, HardwareInfo, ModelPlacement};
use crate::model_name::ModelName;
use crate::server;
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq)]
pub struct LocalModel {
    /// The file to pass to the engine (the first shard of a split model).
    pub path: PathBuf,
    /// Bytes of every shard, links followed.
    pub size_bytes: u64,
    pub name: ModelName,
    pub is_moe: bool,
    pub architecture: Option<String>,
    pub trained_context: Option<i64>,
}

impl LocalModel {
    pub fn size_gb(&self) -> f64 {
        self.size_bytes as f64 / 1_073_741_824.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Fits the cards with room for the context.
    Fits,
    /// Runs, with part of it on the host (experts or the whole model).
    Partial,
    /// Would put more on the cards than they survive; launch is refused.
    Unsafe,
    /// Not enough memory anywhere.
    TooBig,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Fit {
    pub verdict: Verdict,
    pub placement: ModelPlacement,
    /// GB of weights the launch would put on each card.
    pub per_card_gb: f64,
    pub summary: String,
}

fn is_projector(name: &str) -> bool {
    name.to_lowercase().contains("mmproj")
}

/// `name-00001-of-00003.gguf` → (`name`, 1, 3).
fn shard(name: &str) -> Option<(String, u32, u32)> {
    let stem = name.strip_suffix(".gguf").or_else(|| name.strip_suffix(".GGUF"))?;
    let (head, total) = stem.rsplit_once("-of-")?;
    let (base, index) = head.rsplit_once('-')?;
    let (index, total): (u32, u32) = (index.parse().ok()?, total.parse().ok()?);
    (total > 1 && index >= 1 && index <= total).then(|| (base.to_owned(), index, total))
}

/// Every model in these folders (not recursive), sorted by name. Unreadable folders are skipped.
pub fn scan(dirs: &[PathBuf]) -> Vec<LocalModel> {
    let mut out = vec![];
    for dir in dirs {
        let Ok(entries) = std::fs::read_dir(dir) else { continue };
        let mut files: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
        files.sort();
        for path in files {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_owned();
            if !name.to_lowercase().ends_with(".gguf") || name.starts_with('.') || is_projector(&name) {
                continue;
            }
            let p = path.to_string_lossy().into_owned();
            if server::is_draft(&p) {
                continue;
            }
            let size = match shard(&name) {
                Some((_, idx, _)) if idx != 1 => continue,
                Some(_) => server::total_size(&p).unwrap_or(0),
                None => std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0),
            };
            if size == 0 {
                continue;
            }
            let md = gguf::metadata(&path);
            out.push(LocalModel {
                name: ModelName::new(&name),
                size_bytes: size,
                is_moe: md.as_ref().is_some_and(|m| m.is_moe()),
                architecture: md.as_ref().and_then(|m| m.string("general.architecture").map(str::to_owned)),
                trained_context: md.as_ref().and_then(|m| m.trained_context()),
                path,
            });
        }
    }
    out.sort_by(|a, b| a.name.display().to_lowercase().cmp(&b.name.display().to_lowercase()).then(a.path.cmp(&b.path)));
    out
}

/// The most a card may hold, in GB: its VRAM less 0.1 GB (5.9 GB on a D700).
pub fn card_limit_gb(vram_mb: i64) -> f64 {
    vram_mb as f64 / 1024.0 - 0.1
}

/// Where the model would run with `devices` cards, and whether that is allowed.
pub fn fit(model: &LocalModel, hw: &HardwareInfo, ctx: i64, devices: i64) -> Fit {
    let p = model.path.to_string_lossy();
    let spec = catalog::spec_for_path(&p, model.size_bytes as i64, model.is_moe);
    let cards: Vec<_> = hw.gpus.iter().filter(|g| !g.is_integrated).collect();
    let devices = devices.clamp(1, cards.len().max(1) as i64);
    let budget = estimator::usable_vram(hw, devices > 1, devices);
    let placement = if estimator::prefers_host_placement(&spec, hw, ctx, 1.0, Some(budget)) {
        if spec.is_moe { ModelPlacement::ExpertTier } else { ModelPlacement::Host }
    } else {
        ModelPlacement::Card
    };
    let on_cards_gb = match placement {
        ModelPlacement::Card => spec.weights_gb(),
        // the expert tier keeps attention and the hot experts on one card; the plan bounds it
        ModelPlacement::ExpertTier => 0.0,
        ModelPlacement::Host => 0.0,
    };
    let used: Vec<_> = cards.iter().take(devices as usize).collect();
    let per_card = on_cards_gb / devices as f64;
    let unsafe_card = used.iter().any(|g| per_card > card_limit_gb(g.vram_mb));
    let unsafe_total = on_cards_gb > used.iter().map(|g| card_limit_gb(g.vram_mb)).sum::<f64>();
    let ram_ok = spec.weights_gb() * 1.03 <= hw.ram_gb * 0.72;
    let verdict = if !cards.is_empty() && placement == ModelPlacement::Card && (unsafe_card || unsafe_total) {
        Verdict::Unsafe
    } else if placement != ModelPlacement::Card && !ram_ok {
        Verdict::TooBig
    } else if placement == ModelPlacement::Card && !cards.is_empty() {
        Verdict::Fits
    } else {
        Verdict::Partial
    };
    let summary = match verdict {
        Verdict::Fits => format!("{:.1} GB on {} card{}", on_cards_gb, devices, if devices == 1 { "" } else { "s" }),
        Verdict::Partial => match placement {
            ModelPlacement::ExpertTier => "experts on the host, attention on a card".into(),
            _ => "runs on the host".into(),
        },
        Verdict::Unsafe => format!("{:.1} GB per card is over the {:.1} GB a card survives", per_card, used.first().map_or(0.0, |g| card_limit_gb(g.vram_mb))),
        Verdict::TooBig => "too big for this Mac's memory".into(),
    };
    Fit { verdict, placement, per_card_gb: per_card, summary }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::GpuDevice;

    fn mac(cards: usize, ram: f64) -> HardwareInfo {
        HardwareInfo {
            cpu_brand: "Intel(R) Xeon(R) CPU E5-2697 v2 @ 2.70GHz".into(),
            physical_cores: 12,
            logical_cores: 24,
            ram_gb: ram,
            arch: "x86_64".into(),
            model: "Mac Pro (MacPro6,1)".into(),
            os_version: "macOS 12.7".into(),
            gpus: (0..cards as i64).map(|i| GpuDevice::new(i, "AMD FirePro D700", 6144)).collect(),
        }
    }

    fn model(name: &str, gb: f64, moe: bool) -> LocalModel {
        LocalModel {
            path: PathBuf::from(format!("/nonexistent/{name}")),
            size_bytes: (gb * 1_073_741_824.0) as u64,
            name: ModelName::new(name),
            is_moe: moe,
            architecture: None,
            trained_context: None,
        }
    }

    #[test]
    fn shards_parse() {
        assert_eq!(shard("Big-00001-of-00003.gguf"), Some(("Big".into(), 1, 3)));
        assert_eq!(shard("Big-00002-of-00003.gguf"), Some(("Big".into(), 2, 3)));
        assert_eq!(shard("Plain-Q4_K_M.gguf"), None);
        assert_eq!(shard("One-00001-of-00001.gguf"), None);
    }

    #[test]
    fn the_card_limits_hold() {
        assert!((card_limit_gb(6144) - 5.9).abs() < 1e-9);
        // a 4.7 GB 8B fits one D700
        assert_eq!(fit(&model("Qwen3-8B-Q4_K_M.gguf", 4.7, false), &mac(2, 64.0), 4096, 1).verdict, Verdict::Fits);
        // the 14B on one D700 goes to the host, never onto the card
        let f = fit(&model("Qwen3-14B-Q4_K_M.gguf", 8.4, false), &mac(1, 64.0), 4096, 1);
        assert_ne!(f.verdict, Verdict::Unsafe);
        assert_eq!(f.placement, ModelPlacement::Host);
        // split over two cards it is 4.2 GB a card
        assert_eq!(fit(&model("Qwen3-14B-Q4_K_M.gguf", 8.4, false), &mac(2, 64.0), 4096, 2).verdict, Verdict::Fits);
    }

    #[test]
    fn scan_groups_shards_and_skips_companions() {
        let d = std::env::temp_dir().join(format!("xl-models-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        for (n, len) in [("A-Q4_K_M.gguf", 10), ("Big-00001-of-00002.gguf", 7), ("Big-00002-of-00002.gguf", 5),
            ("mmproj-A-F16.gguf", 3), ("A-Q4_K_M.dflash.gguf", 3), ("notes.txt", 3), ("empty.gguf", 0)]
        {
            std::fs::write(d.join(n), vec![0u8; len]).unwrap();
        }
        let found = scan(&[d.clone(), d.join("missing")]);
        let names: Vec<_> = found.iter().map(|m| (m.path.file_name().unwrap().to_string_lossy().into_owned(), m.size_bytes)).collect();
        assert_eq!(names, vec![("A-Q4_K_M.gguf".into(), 10), ("Big-00001-of-00002.gguf".into(), 12)]);
    }
}
