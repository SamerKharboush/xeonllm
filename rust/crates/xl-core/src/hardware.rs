// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! The machine, a model's memory needs, and where and how fast it runs: `HardwareInfo`, `ModelSpec`,
//! `Estimator`, the DFlash memory planner and the GPU peer topology.
//! Port of `Sources/Hardware/Hardware.swift` (0.2.12) with its arithmetic in the same order, so the
//! estimates match to the bit. Golden cases in `tests/golden/hardware-estimates.jsonl`.
//! Detecting the machine (sysctl, Metal) lives with the platform code; everything here takes a snapshot.

use crate::gguf;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuDevice {
    pub index: i64,
    pub name: String,
    #[serde(rename = "vramMB")]
    pub vram_mb: i64,
    /// eGPU (Metal's external location).
    #[serde(default)]
    pub is_external: bool,
    /// iGPU (Metal's low-power device); never auto-selected.
    #[serde(default)]
    pub is_integrated: bool,
    /// Metal peer group: 0 without an Infinity Fabric link, shared with the other members with one.
    #[serde(rename = "peerGroupID", default)]
    pub peer_group_id: u64,
    #[serde(default)]
    pub peer_count: i64,
    /// Metal exposes bf16 only from the Metal 3 family up.
    #[serde(rename = "supportsBF16", default = "yes")]
    pub supports_bf16: bool,
}

fn yes() -> bool {
    true
}

impl GpuDevice {
    pub fn new(index: i64, name: &str, vram_mb: i64) -> GpuDevice {
        GpuDevice {
            index,
            name: name.into(),
            vram_mb,
            is_external: false,
            is_integrated: false,
            peer_group_id: 0,
            peer_count: 0,
            supports_bf16: true,
        }
    }

    /// Rounded, since Metal reports a working set a little off the nominal size.
    pub fn vram_gb(&self) -> i64 {
        (self.vram_mb as f64 / 1024.0).round() as i64
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareInfo {
    pub cpu_brand: String,
    pub physical_cores: i64,
    pub logical_cores: i64,
    #[serde(rename = "ramGB")]
    pub ram_gb: f64,
    pub arch: String,
    /// e.g. "Mac Pro (MacPro7,1)"
    pub model: String,
    /// e.g. "macOS 15.5 Sequoia"
    pub os_version: String,
    pub gpus: Vec<GpuDevice>,
}

impl HardwareInfo {
    /// The card with the most VRAM; the first of equals (Swift's `max(by:)` replaces only on a strict increase).
    pub fn best_gpu(&self) -> Option<&GpuDevice> {
        self.gpus.iter().fold(None, |best: Option<&GpuDevice>, g| match best {
            Some(b) if g.vram_mb <= b.vram_mb => Some(b),
            _ => Some(g),
        })
    }

    /// The brand string without trademarks or clock.
    pub fn cpu_short_name(&self) -> String {
        let mut name = self.cpu_brand.replace("(R)", "").replace("(TM)", "");
        if let Some(at) = name.find('@') {
            name.truncate(at);
        }
        name.replace(" CPU", "").split(' ').filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" ")
    }

    pub fn vram_gb(&self) -> f64 {
        self.best_gpu().map_or(0, |g| g.vram_mb) as f64 / 1024.0
    }

    /// Total VRAM across the split-eligible GPUs.
    pub fn combined_vram_gb(&self) -> f64 {
        self.split_eligible_gpus().iter().map(|g| g.vram_mb).sum::<i64>() as f64 / 1024.0
    }

    /// Discrete cards, or every GPU when there is none.
    pub fn split_eligible_gpus(&self) -> Vec<&GpuDevice> {
        let eligible: Vec<_> = self.gpus.iter().filter(|g| !g.is_integrated).collect();
        if eligible.is_empty() {
            self.gpus.iter().collect()
        } else {
            eligible
        }
    }

    /// GPUs joined by an Infinity Fabric link.
    pub fn peer_groups(&self) -> Vec<Vec<&GpuDevice>> {
        peer_groups(&self.gpus)
    }
}

pub fn peer_groups(gpus: &[GpuDevice]) -> Vec<Vec<&GpuDevice>> {
    let items: Vec<(i64, u64)> = gpus.iter().map(|g| (g.index, g.peer_group_id)).collect();
    peer_topology::group_ids(&items)
        .into_iter()
        .map(|id| {
            let mut members: Vec<_> = gpus.iter().filter(|g| g.peer_group_id == id).collect();
            members.sort_by_key(|g| g.index);
            members
        })
        .collect()
}

/// A model row of the GPU listing: how many cards, and how many GPUs they expose.
#[derive(Debug, Clone, PartialEq)]
pub struct GpuModelGroup {
    pub name: String,
    pub cards: i64,
    pub gpus: i64,
    pub vram_gb: i64,
}

/// A Duo holds two GPUs behind one name, so counting Metal devices doubles the cards.
pub fn dies_per_card(name: &str) -> i64 {
    if name.to_lowercase().contains("duo") {
        2
    } else {
        1
    }
}

pub fn model_groups(gpus: &[GpuDevice]) -> Vec<GpuModelGroup> {
    let mut order: Vec<&str> = vec![];
    let mut counts: BTreeMap<&str, i64> = BTreeMap::new();
    let mut vram: BTreeMap<&str, i64> = BTreeMap::new();
    for g in gpus {
        if !counts.contains_key(g.name.as_str()) {
            order.push(&g.name);
        }
        *counts.entry(&g.name).or_default() += 1;
        vram.insert(&g.name, g.vram_gb());
    }
    order
        .into_iter()
        .map(|name| {
            let dies = dies_per_card(name);
            let count = counts[name];
            GpuModelGroup { name: name.into(), cards: (count + dies - 1) / dies, gpus: count, vram_gb: vram[name] }
        })
        .collect()
}

pub mod peer_topology {
    use super::GpuDevice;
    use std::collections::BTreeMap;

    /// Linked groups (two or more members), largest first, then by their first card.
    pub fn group_ids(items: &[(i64, u64)]) -> Vec<u64> {
        let mut by_group: BTreeMap<u64, Vec<i64>> = BTreeMap::new();
        for &(index, id) in items.iter().filter(|i| i.1 != 0) {
            by_group.entry(id).or_default().push(index);
        }
        let mut ids: Vec<(u64, usize, i64)> =
            by_group.into_iter().filter(|(_, v)| v.len() > 1).map(|(id, v)| (id, v.len(), v.iter().copied().min().unwrap_or(0))).collect();
        ids.sort_by(|a, b| if a.1 == b.1 { a.2.cmp(&b.2) } else { b.1.cmp(&a.1) });
        ids.into_iter().map(|t| t.0).collect()
    }

    pub fn labels(items: &[(i64, u64)]) -> BTreeMap<u64, String> {
        group_ids(items).into_iter().enumerate().map(|(i, id)| (id, letter(i))).collect()
    }

    /// Cards behind one bridge, labelled A, B, …
    pub fn groups(gpus: &[GpuDevice]) -> Vec<(String, Vec<i64>)> {
        let items: Vec<_> = gpus.iter().map(|g| (g.index, g.peer_group_id)).collect();
        let mut labelled: Vec<(u64, String)> = labels(&items).into_iter().collect();
        labelled.sort_by(|a, b| a.1.cmp(&b.1));
        labelled
            .into_iter()
            .map(|(id, label)| {
                let mut indices: Vec<i64> = gpus.iter().filter(|g| g.peer_group_id == id).map(|g| g.index).collect();
                indices.sort();
                (label, indices)
            })
            .collect()
    }

    fn letter(position: usize) -> String {
        if position < 26 {
            ((b'A' + position as u8) as char).to_string()
        } else {
            (position + 1).to_string()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelSpec {
    #[serde(rename = "fileGB")]
    pub file_gb: f64,
    pub params_b: f64,
    pub layers: i64,
    #[serde(rename = "isMoE")]
    pub is_moe: bool,
    /// MoE active parameters (billions); 0 = derive from total.
    #[serde(default)]
    pub active_params_b: f64,
    /// Exact f16 KV bytes per token from the GGUF geometry; 0 = heuristic.
    #[serde(default)]
    pub kv_bytes_per_token: f64,
    /// Routed expert banks; 0 = unknown.
    #[serde(rename = "expertGB", default)]
    pub expert_gb: f64,
    /// Tables the engine reads from disk on demand: not loaded.
    #[serde(rename = "lazyGB", default)]
    pub lazy_gb: f64,
}

const GIB: f64 = 1_073_741_824.0;

impl ModelSpec {
    pub fn new(file_gb: f64, params_b: f64, layers: i64, is_moe: bool) -> ModelSpec {
        ModelSpec { file_gb, params_b, layers, is_moe, active_params_b: 0.0, kv_bytes_per_token: 0.0, expert_gb: 0.0, lazy_gb: 0.0 }
    }

    /// What the engine actually loads into RAM or VRAM.
    pub fn weights_gb(&self) -> f64 {
        0.1f64.max(self.file_gb - self.lazy_gb)
    }

    pub fn apply(&mut self, split: Option<gguf::WeightSplit>) {
        if let Some(s) = split {
            self.expert_gb = s.expert_bytes as f64 / GIB;
            self.lazy_gb = s.lazy_bytes as f64 / GIB;
        }
    }

    /// The real KV geometry; multi-head models cache eight times what the by-size heuristic assumes.
    pub fn kv_bytes_per_token_of(md: &gguf::Metadata) -> f64 {
        let u = |s: &str| md.uint32(s).map(|v| v as i64);
        let (Some(layers), Some(heads_kv)) = (u("block_count"), u("attention.head_count_kv")) else { return 0.0 };
        if layers <= 0 || heads_kv <= 0 {
            return 0.0;
        }
        let key_len = u("attention.key_length").or_else(|| {
            let embd = u("embedding_length")?;
            let heads = u("attention.head_count").filter(|&h| h > 0)?;
            Some(embd / heads)
        });
        let Some(key_len) = key_len.filter(|&k| k > 0) else { return 0.0 };
        let value_len = u("attention.value_length").unwrap_or(key_len);
        // hybrid architectures put full attention on one layer in N
        let interval = u("full_attention_interval").unwrap_or(1);
        let attn_layers = if interval > 1 { (layers + interval - 1) / interval } else { layers };
        (attn_layers * heads_kv * (key_len + value_len) * 2) as f64
    }

    pub fn kv_bytes_per_token_at(path: &Path) -> f64 {
        gguf::metadata(path).map_or(0.0, |m| Self::kv_bytes_per_token_of(&m))
    }

    /// For local models without catalog numbers. `active_from_name` is `ModelName::active_params_b`.
    pub fn estimated(file_bytes: i64, is_moe: bool, active_from_name: Option<f64>, kv_bytes_per_token: f64, split: Option<gguf::WeightSplit>) -> ModelSpec {
        let gb = file_bytes as f64 / GIB;
        let lazy_gb = split.map_or(0, |s| s.lazy_bytes) as f64 / GIB;
        // Q4 is roughly 0.57 GB per billion parameters
        let params = 0.1f64.max(gb - lazy_gb) / 0.57;
        let active = if is_moe { active_from_name.unwrap_or(params * 0.11) } else { 0.0 };
        let mut spec = ModelSpec::new(gb, params, if is_moe { 48 } else { 40 }, is_moe);
        spec.active_params_b = active;
        spec.kv_bytes_per_token = kv_bytes_per_token;
        spec.apply(split);
        spec
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FitLevel {
    No = 0,
    Slow = 1,
    Good = 2,
    Ideal = 3,
}

/// Where a model runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelPlacement {
    Card,
    Host,
    /// One card holds attention, the KV cache and the hot experts; RAM holds every expert.
    ExpertTier,
}

impl ModelPlacement {
    pub fn raw(self) -> &'static str {
        match self {
            Self::Card => "card",
            Self::Host => "host",
            Self::ExpertTier => "expertTier",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryEstimate {
    pub vram_gb: f64,
    pub ram_gb: f64,
    pub suggested_ncmoe: i64,
    pub level: FitLevel,
    /// Estimated t/s band.
    pub expected_speed: String,
    pub placement: ModelPlacement,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DflashMemoryPlan {
    pub gpu_layers: Option<i64>,
    pub estimated_vram_gb: f64,
    pub budget_gb: f64,
}

/// Conservative DFlash preflight: an explicit draft layer count, or no draft.
#[allow(clippy::too_many_arguments)]
pub fn dflash_plan(
    vram_gb: f64,
    reserve_gb: f64,
    base_file_gb: f64,
    base_layers: i64,
    ncmoe: i64,
    ctx: i64,
    main_kv_scale: f64,
    draft_file_gb: f64,
    draft_layers: i64,
    draft_kv_bytes_per_token: f64,
) -> DflashMemoryPlan {
    const DRAFT_COMPUTE_GB: f64 = 1.9;
    let budget = 0f64.max(vram_gb - reserve_gb);
    if !(budget > 0.0 && base_file_gb > 0.0 && base_layers > 0 && draft_file_gb > 0.0 && draft_layers > 0) {
        return DflashMemoryPlan { gpu_layers: None, estimated_vram_gb: f64::INFINITY, budget_gb: budget };
    }
    let resident_base_gb = base_file_gb.min(1.3);
    let expert_gb = 0f64.max(base_file_gb - resident_base_gb);
    let cpu_fraction = 1f64.min(0f64.max(ncmoe as f64 / base_layers as f64));
    let base_weights_gb = resident_base_gb + expert_gb * (1.0 - cpu_fraction);
    let params_b = base_file_gb / 0.57;
    let base_compute_gb = 0.9 + params_b * 0.012;
    let base_kv_gb = 0.021 * 0.max(ctx) as f64 / 1024.0 * main_kv_scale;
    let base_need_gb = base_weights_gb + base_compute_gb + base_kv_gb;
    let draft_kv_gb = draft_kv_bytes_per_token * 0.max(ctx) as f64 / GIB;
    let draft_fixed_gb = DRAFT_COMPUTE_GB + draft_kv_gb;
    let weight_per_layer_gb = draft_file_gb * 1.05 / draft_layers as f64;
    let room = budget - base_need_gb - draft_fixed_gb;
    let layers = draft_layers.min((0f64.max(room) / weight_per_layer_gb).floor() as i64);
    if room < 0.0 {
        return DflashMemoryPlan { gpu_layers: None, estimated_vram_gb: base_need_gb + draft_fixed_gb, budget_gb: budget };
    }
    DflashMemoryPlan {
        gpu_layers: Some(layers),
        estimated_vram_gb: base_need_gb + draft_fixed_gb + layers as f64 * weight_per_layer_gb,
        budget_gb: budget,
    }
}

pub mod estimator {
    use super::*;

    // Decode-speed constants, calibrated to measured truths (Qwen3-8B Q4 ≈ 58 tg on a 384 GB/s card).
    const BW_RAM: f64 = 48.0;
    const MOE_EFF: f64 = 0.48;
    const DEFAULT_BANDWIDTH: f64 = 384.0;
    /// Cards on which a model that does not fit in VRAM belongs on the host (measured, not guessed).
    const HOST_PLACEMENT_CARDS: [&str; 1] = ["firepro d700"];

    /// KV cache size of a quantisation type relative to f16.
    pub fn kv_type_scale(t: &str) -> f64 {
        match t {
            "f16" => 1.0,
            "q8_0" => 0.53,
            "q5_1" => 0.38,
            "q5_0" => 0.36,
            "q4_1" => 0.32,
            _ => 0.30,
        }
    }

    /// One reduction scratch buffer per device and per butterfly step of a tensor split.
    pub fn tensor_split_scratch_gb(spec: &ModelSpec, devices: i64) -> f64 {
        if devices < 2 {
            return 0.0;
        }
        let mut offset_max = devices / 2;
        while offset_max > 0 && (offset_max & (offset_max - 1)) != 0 {
            offset_max -= 1;
        }
        let mut steps = if devices > 2 * offset_max { 1 } else { 0 };
        let mut offset = offset_max;
        while offset >= 1 {
            steps += 1;
            offset /= 2;
        }
        let d = (spec.params_b * 1e9 / (12.0 * 1.max(spec.layers) as f64)).sqrt();
        let bytes = (devices * steps) as f64 * 512.0 * d * 4.0;
        bytes / 1e9
    }

    /// The VRAM a run may use: combined when splitting, one card's otherwise, less 1 GB per card.
    pub fn usable_vram(hw: &HardwareInfo, splitting: bool, devices: i64) -> f64 {
        (if splitting { hw.combined_vram_gb() } else { hw.vram_gb() }) - (if splitting { devices } else { 1 }) as f64
    }

    /// The weights do not fit the VRAM this run may use, on a card measured with this fork, and the host holds them.
    pub fn prefers_host_placement(spec: &ModelSpec, hw: &HardwareInfo, ctx: i64, kv_scale: f64, vram_budget_gb: Option<f64>) -> bool {
        let name = hw.best_gpu().map(|g| g.name.to_lowercase()).unwrap_or_default();
        if !HOST_PLACEMENT_CARDS.iter().any(|c| name.contains(c)) {
            return false;
        }
        let budget = vram_budget_gb.unwrap_or_else(|| usable_vram(hw, false, 1));
        if budget <= 0.0 || spec.weights_gb() <= budget {
            return false;
        }
        let kv_gb = kv_cache(spec, ctx) * kv_scale;
        let need = spec.weights_gb() * 1.03 + kv_gb + 0.9 + spec.params_b * 0.012;
        need <= hw.ram_gb * 0.72
    }

    /// Share of the card's bandwidth decode reaches; the 64-lane cards get nowhere near their own figure.
    pub fn decode_efficiency(gpu: Option<&GpuDevice>) -> f64 {
        let Some(g) = gpu else { return 0.72 };
        let name = g.name.to_lowercase();
        const WIDE: [&str; 10] = ["vega", "radeon vii", "rx 580", "rx 570", "rx 590", "rx 560", "pro 580", "pro 575", "pro 570", "pro 560"];
        if WIDE.iter().any(|w| name.contains(w)) {
            0.27
        } else {
            0.72
        }
    }

    /// Memory bandwidth (GB/s) of the card that runs the model; first match in a longest-first table.
    pub fn bandwidth_gbs(gpu: Option<&GpuDevice>) -> f64 {
        let Some(g) = gpu else { return DEFAULT_BANDWIDTH };
        let name = g.name.to_lowercase();
        const TABLE: &[(&str, f64)] = &[
            ("vega ii", 1024.0), ("radeon vii", 1024.0),
            ("vega 64", 484.0), ("vega 56", 410.0), ("vega frontier", 484.0), ("vega", 484.0),
            ("w6900x", 512.0), ("w6800x", 512.0), ("w6800", 512.0),
            ("6950 xt", 576.0), ("6900 xt", 512.0), ("6800 xt", 512.0), ("rx 6800", 512.0),
            ("6750 xt", 432.0), ("6700 xt", 384.0), ("rx 6700", 384.0),
            ("6650 xt", 280.0), ("6600 xt", 256.0), ("rx 6600", 224.0),
            ("6500 xt", 144.0), ("6400", 128.0),
            ("w5700", 448.0), ("5700 xt", 448.0), ("rx 5700", 448.0),
            ("5600 xt", 288.0), ("5500 xt", 224.0), ("rx 5500", 224.0), ("5300", 168.0),
            ("vii", 1024.0),
            ("rx 590", 256.0), ("rx 580", 256.0), ("rx 570", 224.0), ("rx 560", 112.0),
            ("pro 580", 256.0), ("pro 575", 224.0), ("pro 570", 224.0), ("pro 560", 112.0),
            ("w5500", 224.0), ("w5100", 96.0),
            ("7900 xtx", 960.0), ("7900 xt", 800.0), ("7800 xt", 624.0), ("7700 xt", 432.0),
            ("m4 max", 546.0), ("m3 max", 400.0), ("m2 max", 400.0), ("m1 max", 400.0),
            ("m4 pro", 273.0), ("m3 pro", 150.0), ("m2 pro", 200.0), ("m1 pro", 200.0),
            ("m4", 120.0), ("m3", 100.0), ("m2", 100.0), ("m1", 68.0),
        ];
        TABLE.iter().find(|(k, _)| name.contains(k)).map_or(DEFAULT_BANDWIDTH, |t| t.1)
    }

    fn clamp_speed(tg: f64, effective: f64) -> f64 {
        60f64.max(effective / 4.0).min(4f64.max(tg))
    }

    fn speed_range(tg: f64) -> String {
        format!("~{}-{} t/s", (tg * 0.8).round() as i64, tg.round() as i64)
    }

    pub(crate) fn kv_cache(spec: &ModelSpec, ctx: i64) -> f64 {
        if spec.kv_bytes_per_token > 0.0 {
            return spec.kv_bytes_per_token * ctx as f64 / GIB;
        }
        let per_k = if spec.params_b >= 25.0 {
            0.10
        } else if spec.params_b >= 12.0 {
            0.08
        } else {
            0.05
        };
        per_k * ctx as f64 / 1024.0
    }

    /// Required VRAM/RAM, the suggested expert offload and the fit for a model on this machine.
    pub fn estimate(spec: &ModelSpec, hw: &HardwareInfo, ctx: i64, kv_scale: f64, multi_gpu: bool, tensor_split: bool, ncmoe_override: Option<i64>) -> MemoryEstimate {
        let est = |vram_gb, ram_gb, suggested_ncmoe, level, expected_speed: String| MemoryEstimate {
            vram_gb,
            ram_gb,
            suggested_ncmoe,
            level,
            expected_speed,
            placement: ModelPlacement::Card,
        };
        let split_gpus = hw.gpus.iter().filter(|g| !g.is_integrated).count() as i64;
        let splitting = multi_gpu && split_gpus >= 2;
        let best = hw.best_gpu();
        let bw_vram = bandwidth_gbs(best);
        let dense_eff = decode_efficiency(best);
        let effective_bw = bw_vram * dense_eff;
        let vram_budget = usable_vram(hw, splitting, split_gpus);
        let kv_gb = kv_cache(spec, ctx) * kv_scale;
        let scratch_gb = if splitting && tensor_split { tensor_split_scratch_gb(spec, split_gpus) } else { 0.0 };
        let compute_gb = 0.9 + spec.params_b * 0.012 + scratch_gb;

        if prefers_host_placement(spec, hw, ctx, kv_scale, Some(vram_budget)) {
            let active = if spec.active_params_b > 0.0 { spec.active_params_b } else { spec.params_b * 0.11 };
            let active_gb = active * (spec.weights_gb() / 1f64.max(spec.params_b));
            let tg = clamp_speed(1.0 / 0.0001f64.max(active_gb / BW_RAM), effective_bw);
            let one_card = usable_vram(hw, false, 1);
            return MemoryEstimate {
                vram_gb: if spec.is_moe { one_card } else { 0.0 },
                ram_gb: spec.weights_gb() + kv_gb + compute_gb,
                suggested_ncmoe: 0,
                level: FitLevel::Slow,
                expected_speed: speed_range(tg),
                placement: if spec.is_moe { ModelPlacement::ExpertTier } else { ModelPlacement::Host },
            };
        }

        if !spec.is_moe {
            let need = spec.weights_gb() * 1.03 + kv_gb + compute_gb;
            if need <= vram_budget {
                let tg = clamp_speed(effective_bw / 0.5f64.max(spec.weights_gb()), effective_bw);
                return est(need, 0.7, 0, FitLevel::Ideal, speed_range(tg));
            }
            if spec.weights_gb() * 0.5 <= vram_budget && spec.weights_gb() < hw.ram_gb * 0.6 {
                let on_gpu = 0f64.max(vram_budget - kv_gb - compute_gb);
                let frac_ram = 0f64.max(1f64.min((spec.weights_gb() - on_gpu) / 0.5f64.max(spec.weights_gb())));
                let per_token = spec.weights_gb() * ((1.0 - frac_ram) / effective_bw + frac_ram / BW_RAM);
                let tg = clamp_speed(1.0 / 0.0001f64.max(per_token), effective_bw);
                return est(vram_budget, spec.weights_gb() - vram_budget + 2.0, 0, FitLevel::Slow, speed_range(tg));
            }
            return est(need, 0.0, 0, FitLevel::No, "—".into());
        }

        let dense_gb = if spec.expert_gb > 0.0 { 0.3f64.max(spec.weights_gb() - spec.expert_gb) } else { 1.3 };
        let overhead_gb = dense_gb + 0.1 + kv_gb + compute_gb;
        let experts_gb = if spec.expert_gb > 0.0 { spec.expert_gb } else { 0f64.max(spec.weights_gb() - 1.3) };
        let vram_for_experts = vram_budget - overhead_gb;
        let gpu_experts_gb = experts_gb.min(0f64.max(vram_for_experts));
        let cpu_experts_gb = experts_gb - gpu_experts_gb;
        let ram_need = cpu_experts_gb + 1.0;
        if ram_need > hw.ram_gb * 0.72 {
            return est(vram_budget, ram_need, spec.layers, FitLevel::No, "—".into());
        }
        let auto_ncmoe = if experts_gb > 0.0 { spec.layers.min((spec.layers as f64 * (cpu_experts_gb / experts_gb)).ceil() as i64) } else { 0 };
        let ncmoe = ncmoe_override.map_or(auto_ncmoe, |n| 0.max(spec.layers.min(n)));
        let frac_ram = 1f64.min(ncmoe as f64 / 1.max(spec.layers) as f64);
        let cpu_experts = experts_gb * frac_ram;
        let gpu_experts = experts_gb - cpu_experts;
        let active = if spec.active_params_b > 0.0 { spec.active_params_b } else { spec.params_b * 0.11 };
        let bytes_per_param = spec.weights_gb() / 1f64.max(spec.params_b);
        let active_gb = active * bytes_per_param;
        let per_token = active_gb * ((1.0 - frac_ram) / bw_vram + frac_ram / BW_RAM);
        let tg = clamp_speed(MOE_EFF * (dense_eff / 0.72) / 0.0001f64.max(per_token), effective_bw);
        if ncmoe == 0 {
            return est(spec.weights_gb() + overhead_gb, 0.7, 0, FitLevel::Ideal, speed_range(tg));
        }
        let level = if frac_ram > 0.85 { FitLevel::Slow } else { FitLevel::Good };
        est(overhead_gb + gpu_experts, cpu_experts + 1.0, ncmoe, level, speed_range(tg))
    }

    /// The context a card launch can hold without overcommitting a card (ticket 75); a multiple of 1024, never above `requested`.
    pub fn card_fit_ctx(spec: &ModelSpec, per_card_vram_mb: i64, devices: i64, requested: i64, kv_scale: f64) -> i64 {
        let n = 1.max(devices) as f64;
        let weights_mib = spec.weights_gb() * 1024.0;
        let kv_per_token_mib = kv_cache(spec, 1) * 1024.0 * kv_scale;
        let budget_mib = (per_card_vram_mb - 512) as f64;
        let per_token_mib = kv_per_token_mib / n + 0.02;
        let need = |c: i64| weights_mib / n + c as f64 * per_token_mib + 300.0;
        if !(per_card_vram_mb > 0 && kv_per_token_mib > 0.0 && need(requested) > budget_mib) {
            return requested;
        }
        let fit = (budget_mib - 300.0 - weights_mib / n) / per_token_mib;
        let rounded = if fit.is_finite() && fit > 0.0 { (fit / 1024.0) as i64 * 1024 } else { 0 };
        requested.min(1024.max(rounded))
    }
}

/// "Mac Pro (MacPro7,1)" from the SMBIOS identifier.
pub fn mac_model_name(id: &str) -> String {
    if id.is_empty() {
        return String::new();
    }
    let lower = id.to_lowercase();
    const PAIRS: [(&str, &str); 8] = [
        ("macpro", "Mac Pro"),
        ("macmini", "Mac mini"),
        ("imacpro", "iMac Pro"),
        ("imac", "iMac"),
        ("macbookpro", "MacBook Pro"),
        ("macbookair", "MacBook Air"),
        ("macbook", "MacBook"),
        ("mac", "Mac"),
    ];
    match PAIRS.iter().find(|(p, _)| lower.starts_with(p)) {
        Some((_, friendly)) => format!("{friendly} ({id})"),
        None => id.into(),
    }
}

/// "macOS 15.5 Sequoia".
pub fn macos_version_name(major: i64, minor: i64, patch: i64) -> String {
    let num = if patch == 0 { format!("{major}.{minor}") } else { format!("{major}.{minor}.{patch}") };
    let name = match major {
        11 => "Big Sur",
        12 => "Monterey",
        13 => "Ventura",
        14 => "Sonoma",
        15 => "Sequoia",
        26 => "Tahoe",
        _ => return format!("macOS {num}"),
    };
    format!("macOS {num} {name}")
}
