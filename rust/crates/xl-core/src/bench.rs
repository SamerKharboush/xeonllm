// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! Benchmark results: the stored record, its labels, like-for-like checks, and parsing what llama-bench prints.
//! Port of `Sources/Benchmarks/Benchmark.swift` (0.2.12); golden cases in `tests/golden/benchmark-results.jsonl`.
//! A 0.2.x history (JSON array, dates in seconds since 2001-01-01) loads and saves without losing a field:
//! anything this module does not model, such as the profile snapshot, rides along in `extra`.

use crate::model_name::ModelName;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::sync::LazyLock;

/// The regex llama-bench echoes in its `ot` column when experts live on the host (`ServerSettings.expertsOnHostOverride`).
pub const EXPERTS_ON_HOST_OVERRIDE: &str = r"\.ffn_(up|down|gate|gate_up)_exps\.weight=CPU";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BenchResult {
    pub id: String,
    /// Seconds since 2001-01-01 (Foundation's reference date), as `JSONEncoder` writes a `Date`.
    pub date: f64,
    pub model: String,
    pub ncmoe: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dmoe_k: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamic_moe: Option<String>,
    pub pp: f64,
    pub tg: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ctk: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ctv: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    /// "amd-gpu", "standard-cpu", "standard-auto" or "off".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fa: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peer: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pp_n: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tg_n: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth: Option<i64>,
    /// "real" = server generation; None = raw llama-bench.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accept: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_sha16: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ubatch: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app_version: Option<String>,
    /// Fields this port does not model (the `profile` snapshot among them), kept as they were.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl BenchResult {
    pub fn short_model(&self) -> String {
        ModelName::new(&self.model).title
    }

    /// The quant from the model name, else from the profile's model file name, else "—".
    pub fn quantization(&self) -> String {
        let stored = ModelName::new(&self.model).quant;
        if !stored.is_empty() {
            return stored;
        }
        if let Some(path) = self.extra.get("profile").and_then(|p| p.get("modelPath")).and_then(Value::as_str) {
            let file = path.rsplit('/').next().unwrap_or(path);
            let q = ModelName::new(file).quant;
            if !q.is_empty() {
                return q;
            }
        }
        "—".into()
    }

    fn workload(&self) -> String {
        format!("pp{}/tg{}", self.pp_n.unwrap_or(512), self.tg_n.unwrap_or(128))
    }

    fn real_tg(&self) -> String {
        format!("tg{}", self.tg_n.map_or("?".to_string(), |n| n.to_string()))
    }

    fn is_real(&self) -> bool {
        self.kind.as_deref() == Some("real")
    }

    fn accept_label(&self) -> Option<String> {
        self.accept.map(|a| format!("MTP {}%", (a * 100.0).round() as i64))
    }

    fn offload_label(&self) -> Option<String> {
        if let Some(l) = self.dynamic_moe_label() {
            Some(l)
        } else if let Some(k) = self.dmoe_k.filter(|&k| k > 0) {
            Some(format!("dMoE K{k}"))
        } else if self.ncmoe > 0 {
            Some(format!("ncmoe {}", self.ncmoe))
        } else {
            None
        }
    }

    pub fn config_label(&self) -> String {
        let mut parts: Vec<String> = vec![];
        if self.is_real() {
            parts.push("gen real".into());
        }
        if let (Some(p), Some(t)) = (self.pp_n, self.tg_n) {
            if p != 512 || t != 128 {
                parts.push(format!("pp{p}/tg{t}"));
            }
        }
        if let Some(d) = self.depth.filter(|&d| d > 0) {
            parts.push(format!("d{d}"));
        }
        parts.extend(self.accept_label());
        parts.extend(self.offload_label());
        if let Some(k) = self.ctk.as_deref().filter(|&k| k != "f16") {
            parts.push(format!("K:{k}"));
        }
        if let Some(v) = self.ctv.as_deref().filter(|&v| v != "f16") {
            parts.push(format!("V:{v}"));
        }
        parts.extend(self.fa_label().map(str::to_owned));
        if self.peer == Some(true) {
            parts.push("IF Link".into());
        }
        if let Some(e) = self.engine.as_deref().filter(|&e| e != "bundled") {
            parts.push(e.into());
        }
        if parts.is_empty() {
            "base".into()
        } else {
            parts.join(" · ")
        }
    }

    pub fn dynamic_moe_label(&self) -> Option<String> {
        Some(match self.dynamic_moe.as_deref()? {
            "dmoe_bounded" => "Dynamic MoE · RAM".into(),
            "legacy_offload" => format!("Dynamic MoE · ncmoe {}", self.ncmoe),
            _ => "Dynamic MoE".into(),
        })
    }

    pub fn fa_label(&self) -> Option<&'static str> {
        match self.fa.as_deref()? {
            "amd-gpu" => Some("FA AMD GPU"),
            "standard-cpu" => Some("FA CPU"),
            "standard-auto" => Some("FA auto"),
            _ => None,
        }
    }

    /// Workload line next to every figure; an old result with no sizes was always pp512/tg128/d0.
    pub fn workload_display_line(&self) -> String {
        let mut values: Vec<String> = if self.is_real() {
            vec![format!("fixed prompt/{}", self.real_tg()), "real".into()]
        } else {
            vec![self.workload(), format!("d{}", self.depth.unwrap_or(0)), "llama-bench".into()]
        };
        if self.is_real() {
            if let Some(d) = self.depth.filter(|&d| d > 0) {
                values.insert(1, format!("d{d}"));
            }
        }
        values.extend(self.accept_label());
        values.extend(self.offload_label());
        values.join(" · ")
    }

    pub fn engine_identity_line(&self) -> String {
        let mut v = vec![];
        if let Some(a) = &self.app_version {
            v.push(format!("v{a}"));
        }
        if let Some(s) = &self.engine_sha16 {
            v.push(format!("sha:{s}"));
        }
        if let Some(u) = self.ubatch {
            v.push(format!("ub:{u}"));
        }
        v.join(" · ")
    }

    pub fn storage_line(&self) -> String {
        let mut v = vec![format!("KV {}/{}", self.ctk.as_deref().unwrap_or("—"), self.ctv.as_deref().unwrap_or("—"))];
        if self.peer == Some(true) {
            v.push("IF Link".into());
        }
        v.join(" · ")
    }

    /// Why two runs are not like for like (workload, depth, engine, ubatch, batch, split, device, threads, FA), or None.
    pub fn not_like_for_like_reason(&self, other: &BenchResult) -> Option<String> {
        if self.kind != other.kind {
            return Some(format!(
                "kind {} vs {}",
                self.kind.as_deref().unwrap_or("llama-bench"),
                other.kind.as_deref().unwrap_or("llama-bench")
            ));
        }
        let shape = |r: &BenchResult| if r.is_real() { r.real_tg() } else { r.workload() };
        let (mine, theirs) = (shape(self), shape(other));
        if mine != theirs {
            return Some(format!("workload {mine} vs {theirs}"));
        }
        let (d1, d2) = (self.depth.unwrap_or(0), other.depth.unwrap_or(0));
        if d1 != d2 {
            return Some(format!("depth {d1} vs {d2}"));
        }
        fn differ<T: PartialEq + std::fmt::Display>(label: &str, a: &Option<T>, b: &Option<T>) -> Option<String> {
            match (a, b) {
                (Some(x), Some(y)) if x != y => Some(format!("{label} {x} vs {y}")),
                _ => None,
            }
        }
        differ("engine sha", &self.engine_sha16, &other.engine_sha16)
            .or_else(|| differ("ub", &self.ubatch, &other.ubatch))
            .or_else(|| differ("batch", &self.batch, &other.batch))
            .or_else(|| differ("split", &self.split_mode, &other.split_mode))
            .or_else(|| differ("device", &self.device, &other.device))
            .or_else(|| differ("threads", &self.threads, &other.threads))
            .or_else(|| differ("FA", &self.fa, &other.fa))
    }
}

/// llama-bench echoes the expert override regex as a table cell; show what it means instead.
pub fn readable_output(value: &str) -> String {
    if !value.contains(EXPERTS_ON_HOST_OVERRIDE) {
        return value.into();
    }
    let cell = format!("| {EXPERTS_ON_HOST_OVERRIDE}");
    value
        .split('\n')
        .map(|line| {
            if !line.starts_with('|') {
                return line.to_owned();
            }
            let Some(at) = line.find(&cell) else { return line.to_owned() };
            let rest = line[at + cell.len()..].trim_start_matches(' ');
            format!("{}| {:<21} {rest}", &line[..at], "Dynamic MoE")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Fraction of the device's free VRAM the Metal buffers in a verbose llama-bench log take, with a prefetch allowance.
pub fn vram_fraction_from_log(text: &str) -> Option<f64> {
    fn mib(text: &str, pattern: &str) -> Option<f64> {
        let m = Regex::new(pattern).unwrap().find(text)?;
        m.as_str().split(|c: char| !c.is_ascii_digit() && c != '.').filter(|s| !s.is_empty()).filter_map(crate::subtitles::swift_double).last()
    }
    let total = mib(text, r"[0-9]+ MiB free").filter(|&t| t > 0.0 && t < 1_000_000.0)?;
    let model = mib(text, r"MTL0_Private model buffer size = *[0-9.]+ MiB").filter(|&m| m > 0.0)?;
    let compute = mib(text, r"MTL0_Private compute buffer size = *[0-9.]+ MiB").unwrap_or(0.0);
    let kv = mib(text, r"MTL0_Private KV buffer size = *[0-9.]+ MiB").unwrap_or(0.0);
    let rs = mib(text, r"MTL0_Private RS buffer size = *[0-9.]+ MiB").unwrap_or(0.0);
    let slots = 650.0;
    Some((model + compute + kv + rs + slots) / total)
}

/// The `avg ± stdev` t/s of a test row (`pp512`, `tg128`) in llama-bench's table.
pub fn speed(output: &str, test: &str) -> Option<f64> {
    static RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"([0-9]+\.[0-9]+) ±").unwrap());
    let needle = format!(" {test} ");
    output.split('\n').filter(|l| !l.is_empty() && l.contains(&needle)).find_map(|l| RE.captures(l).and_then(|c| c[1].parse().ok()))
}

/// The fastest prompt among candidates within the VRAM ceiling. On a tie in speed, the higher ncmoe (less VRAM):
/// 0.2.x picked by dictionary order there, which changed between runs.
pub fn best_sweep_candidate(pp: &BTreeMap<i64, f64>, vram: &BTreeMap<i64, f64>, ceiling: f64) -> Option<i64> {
    pp.iter()
        .filter(|(k, _)| vram.get(k).copied().unwrap_or(0.0) <= ceiling)
        .fold(None, |best: Option<(i64, f64)>, (&k, &v)| match best {
            Some((_, bv)) if v < bv => best,
            _ => Some((k, v)),
        })
        .map(|b| b.0)
}

/// A few layers above the lowest safe offload, but below the prefetch cliff.
pub fn sweep_headroom_candidate(lowest_safe: i64, cliff: Option<i64>, margin: i64) -> i64 {
    let preferred = lowest_safe + margin;
    match cliff {
        None => preferred,
        Some(c) => lowest_safe.max(preferred.min(c - 1)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speeds_from_a_table() {
        let t = "| model | test | t/s |\n| x | pp512 | 412.50 ± 1.20 |\n| x | tg128 | 51.20 ± 0.05 |";
        assert_eq!(speed(t, "pp512"), Some(412.5));
        assert_eq!(speed(t, "tg128"), Some(51.2));
        assert_eq!(speed(t, "tg256"), None);
    }

    #[test]
    fn ties_go_to_less_vram() {
        let pp: BTreeMap<i64, f64> = [(1, 5.0), (2, 5.0)].into();
        assert_eq!(best_sweep_candidate(&pp, &BTreeMap::new(), 0.9), Some(2));
    }
}
