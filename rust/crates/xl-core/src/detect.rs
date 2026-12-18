// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! The machine as the app sees it, from `sysctl` and `system_profiler`.
//!
//! Interim: the 0.2 app read the GPUs from Metal (`MTLCopyAllDevices`, working-set size, peer groups); the Metal
//! host (ticket 18) brings that back. Until then the cards come in Metal's order (`_spdisplays_metal_slot`) with
//! their nominal VRAM, and peer groups are unknown (0, so no bridge is assumed).

use crate::hardware::{self, GpuDevice, HardwareInfo};
use serde_json::Value;
use std::process::Command;

fn run(cmd: &str, args: &[&str]) -> String {
    Command::new(cmd).args(args).output().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned()).unwrap_or_default()
}

/// "6 GB" / "1536 MB" → MiB.
pub fn parse_vram_mb(s: &str) -> Option<i64> {
    let mut it = s.split_whitespace();
    let n: f64 = it.next()?.parse().ok()?;
    match it.next()?.to_ascii_uppercase().as_str() {
        "GB" => Some((n * 1024.0) as i64),
        "MB" => Some(n as i64),
        _ => None,
    }
}

/// The GPUs in `system_profiler SPDisplaysDataType -json`, in Metal's order.
pub fn parse_displays(json: &str) -> Vec<GpuDevice> {
    let Ok(v) = serde_json::from_str::<Value>(json) else { return vec![] };
    let Some(items) = v["SPDisplaysDataType"].as_array() else { return vec![] };
    let mut cards: Vec<(i64, usize, GpuDevice)> = items
        .iter()
        .enumerate()
        .filter_map(|(i, g)| {
            let name = g["sppci_model"].as_str()?.to_owned();
            let shared = g["spdisplays_vram_shared"].as_str();
            let vram = g["spdisplays_vram"].as_str().or(shared).and_then(parse_vram_mb)?;
            let slot = g["_spdisplays_metal_slot"].as_str().and_then(|s| s.parse().ok()).unwrap_or(i64::MAX);
            let mut d = GpuDevice::new(0, &name, vram);
            d.is_integrated = shared.is_some() || g["spdisplays_vendor"].as_str().is_some_and(|v| v.contains("intel"));
            d.is_external = g["sppci_bus"].as_str().is_some_and(|b| b.contains("thunderbolt") || b.contains("egpu"));
            d.supports_bf16 = g["spdisplays_mtlgpufamilysupport"].as_str().is_some_and(|f| f.contains("metal3") || f.contains("metal4"));
            Some((slot, i, d))
        })
        .collect();
    cards.sort_by_key(|(slot, i, _)| (*slot, *i));
    cards.into_iter().enumerate().map(|(i, (_, _, mut d))| {
        d.index = i as i64;
        d
    }).collect()
}

pub fn detect() -> HardwareInfo {
    let num = |k: &str| run("/usr/sbin/sysctl", &["-n", k]).parse::<i64>().unwrap_or(0);
    let version = run("/usr/bin/sw_vers", &["-productVersion"]);
    let parts: Vec<i64> = version.split('.').map(|p| p.parse().unwrap_or(0)).collect();
    let id = run("/usr/sbin/sysctl", &["-n", "hw.model"]);
    HardwareInfo {
        cpu_brand: run("/usr/sbin/sysctl", &["-n", "machdep.cpu.brand_string"]),
        physical_cores: num("hw.physicalcpu").max(1),
        logical_cores: num("hw.logicalcpu").max(1),
        ram_gb: num("hw.memsize") as f64 / 1_073_741_824.0,
        arch: std::env::consts::ARCH.into(),
        model: hardware::mac_model_name(&id),
        os_version: hardware::macos_version_name(
            parts.first().copied().unwrap_or(0),
            parts.get(1).copied().unwrap_or(0),
            parts.get(2).copied().unwrap_or(0),
        ),
        gpus: parse_displays(&run("/usr/sbin/system_profiler", &["SPDisplaysDataType", "-json"])),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cards_in_metal_order() {
        let json = r#"{"SPDisplaysDataType":[
          {"sppci_model":"AMD FirePro D700","spdisplays_vram":"6 GB","_spdisplays_metal_slot":"2","spdisplays_vendor":"sppci_vendor_amd","spdisplays_mtlgpufamilysupport":"spdisplays_metal2","sppci_bus":"spdisplays_pcie_device"},
          {"sppci_model":"AMD FirePro D700","spdisplays_vram":"6 GB","_spdisplays_metal_slot":"1","spdisplays_vendor":"sppci_vendor_amd","spdisplays_mtlgpufamilysupport":"spdisplays_metal2"},
          {"sppci_model":"Intel UHD Graphics 630","spdisplays_vram_shared":"1536 MB","spdisplays_vendor":"sppci_vendor_intel","spdisplays_mtlgpufamilysupport":"spdisplays_metal3"},
          {"_name":"no model"}]}"#;
        let g = parse_displays(json);
        assert_eq!(g.len(), 3);
        assert_eq!((g[0].index, g[0].vram_mb, g[0].supports_bf16, g[0].is_integrated), (0, 6144, false, false));
        assert_eq!(g[2].name, "Intel UHD Graphics 630");
        assert!(g[2].is_integrated && g[2].supports_bf16);
        assert_eq!(parse_vram_mb("1536 MB"), Some(1536));
        assert_eq!(parse_displays("not json"), vec![]);
    }
}
