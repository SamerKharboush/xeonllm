// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! The engine launch as the settings describe it (`ServerSettings`): the command line and the environment the
//! engine gets, the placement of the model, and the per-model choices (projector, MTP head, DFlash draft, n-gram
//! drafting). Everything the 0.2 app read from the machine or from its defaults while building these comes in
//! through [`LaunchContext`], so a launch is a pure function of the settings and the context, and tests state
//! the machine instead of inheriting it.

use crate::catalog;
use crate::gguf;
use crate::gpu_arch;
use crate::hardware::{estimator, dflash_plan, DflashMemoryPlan, GpuDevice, HardwareInfo, ModelPlacement, ModelSpec};
use crate::launch;
use crate::model_name::ModelName;
use regex::Regex;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

const GIB: f64 = 1_073_741_824.0;

pub const KV_CACHE_TYPES: [&str; 9] = ["f16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl", "turbo4", "turbo3"];

/// Drops a KV type left over from the retired turbo engine.
pub fn sanitized_kv(value: Option<&str>, default: &str) -> String {
    match value {
        Some(v) if KV_CACHE_TYPES.contains(&v) => v.to_owned(),
        _ => default.to_owned(),
    }
}

/// The settings a launch is built from (the 0.2 `ServerSettings`, field for field).
#[derive(Debug, Clone, PartialEq)]
pub struct ServerSettings {
    pub server_binary: String,
    pub model_path: String,
    pub port: i64,
    pub ngl: i64,
    pub ncmoe: i64,
    pub ctx: i64,
    pub context_automatic: bool,
    pub threads: i64,
    pub flash_attn: String,
    pub no_mmap: bool,
    pub jinja: bool,
    pub vram_reserve_mb: i64,
    pub gpu_index: i64,
    pub gpu_list: Vec<i64>,
    pub extra_args: String,
    pub embeddings: bool,
    pub agent_tools_enabled: bool,
    pub sympy_enabled: bool,
    pub scientific_enabled: bool,
    pub math_agent_enabled: bool,
    pub ui_mcp_proxy: bool,
    pub tools_runtime: String,
    pub cache_type_k: String,
    pub cache_type_v: String,
    pub mlock: bool,
    pub cache_ram: i64,
    pub reasoning_inline: bool,
    pub default_reasoning: String,
    pub default_max_tokens: i64,
    pub parallel_slots: i64,
    pub separate_kv: bool,
    pub api_key_enabled: bool,
    pub local_network_discovery: bool,
    pub spec_mtp: bool,
    pub fa_amd: bool,
    pub prefetch_experts: bool,
    pub ubatch: i64,
    pub router_mode: bool,
    pub router_models_max: i64,
    pub persist_cache: bool,
    pub multi_gpu: bool,
    pub multi_gpu_count: i64,
    pub split_mode: String,
    pub split_group_size: i64,
    pub mgpu_events: bool,
    pub mgpu_peer: bool,
    pub force_private_buffers: bool,
    pub cache_reuse: bool,
    pub load_vision: bool,
    pub image_max_tokens: i64,
    pub bench_pp: i64,
    pub bench_tg: i64,
    pub bench_depth: i64,
    pub dynamic_moe_enabled: bool,
    pub execution_mode: String,
    pub auto_kv_mode: String,
    pub dynamic_moe_lean_ram: bool,
    /// Set from the plan preview before launch.
    pub planned_mode: Option<String>,
    /// The retry after Dynamic MoE could not lock its expert bank.
    pub plan_without_dmoe: bool,
    /// Where the model runs; `Card` until [`ServerSettings::resolve_placement`] decides.
    pub placement: ModelPlacement,
}

impl Default for ServerSettings {
    fn default() -> Self {
        ServerSettings {
            server_binary: String::new(),
            model_path: String::new(),
            port: 8080,
            ngl: 99,
            ncmoe: 0,
            ctx: 16384,
            context_automatic: false,
            threads: 1,
            flash_attn: "auto".into(),
            no_mmap: true,
            jinja: true,
            vram_reserve_mb: 0,
            gpu_index: -1,
            gpu_list: vec![],
            extra_args: String::new(),
            embeddings: false,
            agent_tools_enabled: false,
            sympy_enabled: false,
            scientific_enabled: false,
            math_agent_enabled: false,
            ui_mcp_proxy: false,
            tools_runtime: String::new(),
            cache_type_k: "f16".into(),
            cache_type_v: "f16".into(),
            mlock: false,
            cache_ram: 2048,
            reasoning_inline: false,
            default_reasoning: "model".into(),
            default_max_tokens: 0,
            parallel_slots: 1,
            separate_kv: false,
            api_key_enabled: false,
            local_network_discovery: false,
            spec_mtp: false,
            fa_amd: true,
            prefetch_experts: true,
            ubatch: 0,
            router_mode: false,
            router_models_max: 1,
            persist_cache: false,
            multi_gpu: false,
            multi_gpu_count: 0,
            split_mode: "layer".into(),
            split_group_size: 0,
            mgpu_events: true,
            mgpu_peer: true,
            force_private_buffers: false,
            cache_reuse: true,
            load_vision: true,
            image_max_tokens: 0,
            bench_pp: 512,
            bench_tg: 128,
            bench_depth: 0,
            dynamic_moe_enabled: false,
            execution_mode: "auto".into(),
            auto_kv_mode: "auto".into(),
            dynamic_moe_lean_ram: false,
            planned_mode: None,
            plan_without_dmoe: false,
            placement: ModelPlacement::Card,
        }
    }
}

/// Per-model choices the 0.2 app kept in its defaults, keyed by model path.
#[derive(Debug, Clone, Default)]
pub struct ModelPrefs {
    pub mtp_disabled: BTreeSet<String>,
    pub context_draft: BTreeSet<String>,
    pub repeatable_answers: BTreeSet<String>,
    pub extra_args: BTreeMap<String, String>,
    pub prefetch_cliff: BTreeMap<String, i64>,
    /// A path pins a projector, "" turns vision off.
    pub mmproj_override: BTreeMap<String, String>,
    /// `model + "\u{1}" + projector` pairs that failed to load together.
    pub incompatible_mmproj: BTreeSet<String>,
    /// "off" | "auto" | "forced" per model.
    pub dflash_modes: BTreeMap<String, String>,
    pub dflash_disabled: BTreeSet<String>,
}

impl ModelPrefs {
    pub fn mtp_enabled(&self, path: &str) -> bool {
        !self.mtp_disabled.contains(path)
    }
    pub fn is_incompatible_mmproj(&self, model: &str, projector: &str) -> bool {
        self.incompatible_mmproj.contains(&format!("{model}\u{1}{projector}"))
    }
    pub fn dflash_mode(&self, path: &str) -> DflashMode {
        match self.dflash_modes.get(path).map(String::as_str) {
            Some("off") => DflashMode::Off,
            Some("auto") => DflashMode::Auto,
            Some("forced") => DflashMode::Forced,
            _ if self.dflash_disabled.contains(path) => DflashMode::Off,
            _ => DflashMode::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DflashMode {
    Off,
    Auto,
    Forced,
}

impl DflashMode {
    pub fn raw(self) -> &'static str {
        match self {
            DflashMode::Off => "off",
            DflashMode::Auto => "auto",
            DflashMode::Forced => "forced",
        }
    }
}

/// The API key store (the macOS keychain in the app; a fixed value in tests).
pub trait Keychain: Send + Sync {
    fn api_key(&self) -> String;
}

pub struct FixedKey(pub String);

impl Keychain for FixedKey {
    fn api_key(&self) -> String {
        self.0.clone()
    }
}

/// The tool servers the engine hosts (SymPy, the scientific stack, MCP servers, extensions).
pub trait ToolServers: Send + Sync {
    /// Engine arguments that start the tool servers, empty when none is on.
    fn server_arguments(&self, sympy: bool, scientific: bool, agent: bool) -> Vec<String>;
    /// Environment the tool servers and engine extensions need.
    fn engine_environment(&self) -> BTreeMap<String, String>;
}

pub struct NoTools;

impl ToolServers for NoTools {
    fn server_arguments(&self, _: bool, _: bool, _: bool) -> Vec<String> {
        vec![]
    }
    fn engine_environment(&self) -> BTreeMap<String, String> {
        BTreeMap::new()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuStat {
    pub id: i64,
    pub free_mb: i64,
}

/// Everything a launch reads besides the settings.
pub struct LaunchContext {
    /// The machine; its GPUs are the ones the engine's Metal backend enumerates, in that order.
    pub hardware: HardwareInfo,
    /// Cards a GPU fault took out of service (`CardHealth.excluded`).
    pub excluded_cards: BTreeSet<i64>,
    /// Free VRAM per card now (`VRAMMonitor.snapshot`).
    pub vram: Vec<GpuStat>,
    /// Test seam for the bridge topology; `None` reads it from the GPUs' peer groups.
    pub peer_bridge_override: Option<bool>,
    pub apple_silicon: bool,
    pub app_version: String,
    /// The app's own environment, which the engine inherits.
    pub inherited_env: BTreeMap<String, String>,
    /// PATH for the engine: the login-shell PATH merged with the bundled tool locations.
    pub merged_path: String,
    /// The bundled web chat's `--path`/`--ui-config`/`--tiles-path` arguments.
    pub chat_ui_args: Vec<String>,
    pub prefs: ModelPrefs,
    pub keychain: Box<dyn Keychain>,
    pub tools: Box<dyn ToolServers>,
    /// The app's support directory: slot caches, router presets and plan files live under it.
    pub app_support: PathBuf,
}

impl LaunchContext {
    pub fn gpus(&self) -> &[GpuDevice] {
        &self.hardware.gpus
    }
    fn peer_bridge_available(&self) -> bool {
        self.peer_bridge_override.unwrap_or_else(|| self.hardware.peer_groups().iter().any(|g| g.len() >= 2))
    }
}

/// Swift's `max(by:)`: the first of the maximal elements.
fn first_max_by<T, K: PartialOrd>(items: impl IntoIterator<Item = T>, key: impl Fn(&T) -> K) -> Option<T> {
    let mut best: Option<(T, K)> = None;
    for item in items {
        let k = key(&item);
        match &best {
            Some((_, bk)) if !(*bk < k) => {}
            _ => best = Some((item, k)),
        }
    }
    best.map(|(t, _)| t)
}

// ---- model facts read from the file ----

pub fn gguf_u32(suffix: &str, path: &str) -> Option<u32> {
    gguf::metadata(Path::new(path)).and_then(|m| m.uint32(suffix))
}

pub fn gguf_string(key: &str, path: &str) -> Option<String> {
    gguf::metadata(Path::new(path)).and_then(|m| m.string(key).map(str::to_owned))
}

pub fn model_is_moe(path: &str) -> bool {
    gguf::metadata(Path::new(path)).is_some_and(|m| m.is_moe())
}

fn file_size(path: &str) -> i64 {
    std::fs::metadata(path).map(|m| m.len() as i64).unwrap_or(0)
}

/// Whether the GGUF ships the MTP head: the tensors decide, since quantizers often strip it and keep the count.
pub fn model_has_mtp(path: &str) -> bool {
    if gguf_u32("nextn_predict_layers", path) == Some(0) {
        return false;
    }
    gguf::has_next_n_tensor(Path::new(path))
}

pub fn model_supports_turbo_kv(path: &str) -> bool {
    let Some(md) = gguf::metadata(Path::new(path)) else { return false };
    let key = md.uint32("attention.key_length").or_else(|| md.uint32("attention.key_length_mla")).or_else(|| {
        let e = md.uint32("embedding_length")?;
        let h = md.uint32("attention.head_count").filter(|&h| h > 0)?;
        (e % h == 0).then_some(e / h)
    });
    let value = md.uint32("attention.value_length").or_else(|| md.uint32("attention.value_length_mla")).or(key);
    let (Some(k), Some(v)) = (key, value) else { return false };
    if k == 0 || v == 0 {
        return false;
    }
    let padded = k.max(v).div_ceil(128) * 128;
    [128, 256, 384, 512, 640].contains(&padded)
}

/// Architectures the engine refuses to tensor-split (`llm_arch_supports_sm_tensor`).
pub const NO_TENSOR_SPLIT_ARCHITECTURES: [&str; 31] = [
    "grok", "mpt", "plamo2", "minicpm3", "gemma3n", "mamba", "mamba2", "jamba", "falcon-h1", "olmo2", "olmoe",
    "deepseek2", "deepseek32", "hy_v4", "dots3note", "glm-dsa", "bitnet", "t5", "nemotron_h", "nemotron_h_moe",
    "granitehybrid", "lfm3", "minimax-01", "minimax-m2", "minimax-m3", "mistral4", "kimi-linear", "bailingmoe3",
    "kimi-k3", "glm5-next", "qwen3tts",
];

/// GPUs a tensor split can divide this model's experts among, `None` when nothing limits it.
pub fn tensor_split_limit(path: &str) -> Option<i64> {
    if path.is_empty() {
        return None;
    }
    if gguf_string("general.architecture", path).is_some_and(|a| NO_TENSOR_SPLIT_ARCHITECTURES.contains(&a.as_str())) {
        return Some(1);
    }
    gguf::tensor_flags(Path::new(path)).has_expert_scale_tensor.then_some(1)
}

/// A dense model on a card prefills in 128-token batches (beta 8 ticket 18); see the 0.2 notes for the bands.
pub const DENSE_CARD_UBATCH: i64 = 128;

pub fn dense_card_ubatch_for_model(path: &str, ctx: i64) -> i64 {
    let band = dense_card_band(path);
    if ctx <= 4096 {
        return band;
    }
    DENSE_CARD_UBATCH.min(deep_context_ubatch(path, ctx))
}

fn deep_context_ubatch(path: &str, ctx: i64) -> i64 {
    let padded = (ctx.max(0) + 255) / 256 * 256;
    let heads = attention_head_count(path).unwrap_or(64);
    let cap = 512.0 * 1024.0 * 1024.0;
    for u in [128, 64, 32, 16] {
        if u as f64 * padded as f64 * heads as f64 * 4.0 <= cap {
            return u;
        }
    }
    16
}

fn attention_head_count(path: &str) -> Option<i64> {
    let md = gguf::metadata(Path::new(path))?;
    if let Some(h) = md.uint32_max("attention.head_count").filter(|&h| h > 0) {
        return Some(h as i64);
    }
    md.uint32("attention.head_count").filter(|&h| h > 0).map(|h| h as i64)
}

fn dense_card_band(path: &str) -> i64 {
    let Some(md) = gguf::metadata(Path::new(path)) else { return DENSE_CARD_UBATCH };
    let bytes = file_size(path);
    if bytes <= 0 {
        return DENSE_CARD_UBATCH;
    }
    let gb = bytes as f64 / GIB;
    let f16 = matches!(md.file_type_label(), Some("F16") | Some("BF16"));
    if (f16 && gb <= 4.0) || gb <= 1.5 {
        512
    } else if gb <= 3.5 {
        256
    } else {
        DENSE_CARD_UBATCH
    }
}

// ---- companion files: projector, MTP head, DFlash draft ----

fn stem_of(path: &str) -> String {
    let file = path.rsplit('/').next().unwrap_or(path);
    match file.rfind('.') {
        Some(d) if d > 0 => file[..d].to_owned(),
        _ => file.to_owned(),
    }
}

fn dir_of(path: &str) -> PathBuf {
    Path::new(path).parent().map(Path::to_path_buf).unwrap_or_default()
}

fn list_dir(dir: &Path) -> Option<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok().map(|e| e.path())).collect();
    v.sort();
    Some(v)
}

fn ext_is_gguf(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

fn name_of(p: &Path) -> String {
    p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_owned()
}

/// The multimodal projector paired with a model, if any (`mmprojPath(forModel:)`).
pub fn mmproj_path(model: &str, prefs: &ModelPrefs) -> Option<String> {
    if model.is_empty() {
        return None;
    }
    let name = stem_of(model);
    if name.to_lowercase().contains("mmproj") {
        return None;
    }
    if let Some(o) = prefs.mmproj_override.get(model) {
        if o.is_empty() {
            return None;
        }
        if Path::new(o).exists() {
            return Some(o.clone());
        }
    }
    let files = list_dir(&dir_of(model))?;
    let mut projectors: Vec<PathBuf> =
        files.into_iter().filter(|f| ext_is_gguf(f) && name_of(f).to_lowercase().contains("mmproj")).collect();
    if projectors.is_empty() {
        return None;
    }
    let model_embd = gguf_u32("embedding_length", model);
    if let Some(e) = model_embd {
        projectors.retain(|p| gguf_u32("projection_dim", &p.to_string_lossy()).is_none_or(|d| d == e));
        if projectors.is_empty() {
            return None;
        }
    }
    projectors.retain(|p| !prefs.is_incompatible_mmproj(model, &p.to_string_lossy()));
    if projectors.is_empty() {
        return None;
    }
    let core = |s: &str| -> String { s.to_lowercase().replace("mmproj", "").chars().filter(|c| c.is_alphanumeric()).collect() };
    let mn = core(&name);
    if mn.is_empty() {
        return None;
    }
    if let Some(p) = projectors.iter().find(|p| core(&stem_of(&p.to_string_lossy())) == mn) {
        return Some(p.to_string_lossy().into_owned());
    }
    let e = model_embd?;
    let family = |v: &str| -> String { ModelName::new(v).title.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect() };
    let same = |a: &str, b: &str| a.chars().count() >= 5 && b.chars().count() >= 5 && (a == b || a.starts_with(b) || b.starts_with(a));
    let mf = family(&name);
    let matches: Vec<&PathBuf> = projectors
        .iter()
        .filter(|p| gguf_u32("projection_dim", &p.to_string_lossy()) == Some(e) && same(&mf, &family(&name_of(p))))
        .collect();
    (matches.len() == 1).then(|| matches[0].to_string_lossy().into_owned())
}

/// A bf16 projector aborts the engine on a card without the Metal 3 family; the tower then stays on the CPU.
pub fn projector_needs_cpu(mmproj: &str, gpus: &[GpuDevice]) -> bool {
    gguf::tensor_flags(Path::new(mmproj)).has_bf16_tensor && gpus.iter().any(|g| !g.is_integrated && !g.supports_bf16)
}

/// A DFlash, DSpark or MTP speculative-decoding draft (`GGUFFile.isDraft`).
pub fn is_draft(path: &str) -> bool {
    let name = name_of(Path::new(path)).to_lowercase();
    if name.contains("dflash") || name.contains("dspark") {
        return true;
    }
    let md = gguf::metadata(Path::new(path));
    if name.starts_with("mtp-") || name.ends_with(".mtp.gguf") || name.contains("-mtp-") || name.ends_with("-mtp.gguf") {
        let assistant = md.as_ref().and_then(|m| m.string("general.architecture")).is_some_and(|a| a.ends_with("assistant"));
        return assistant || !md.as_ref().is_some_and(|m| m.holds_whole_layers());
    }
    if md.as_ref().and_then(|m| m.string("nextn_shared_target_tensors")).is_some() {
        return true;
    }
    md.as_ref().and_then(|m| m.string("general.architecture")) == Some("dflash")
}

static MTP_MARKER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^((i?q\d+(_[a-z0-9]+)*)|(\d{5}))$").unwrap());

/// What is left of a file name once quant, precision, shard and MTP markers are gone.
pub fn mtp_stem(file_name: &str) -> String {
    let mut s = file_name.to_lowercase();
    if let Some(t) = s.strip_suffix(".gguf") {
        s = t.to_owned();
    }
    s = s.replace(".mtp.", "-mtp-");
    if let Some(t) = s.strip_suffix(".mtp") {
        s = format!("{t}-mtp");
    }
    let mut parts: Vec<&str> = s.split('-').filter(|p| !p.is_empty()).collect();
    let marker = |t: &str| {
        ["ud", "mtp", "nextn", "shared", "draft", "of", "f16", "f32", "bf16", "mxfp4", "xl", "xs", "s", "m", "l", "k"].contains(&t)
            || MTP_MARKER.is_match(t)
    };
    while parts.first().is_some_and(|t| marker(t)) {
        parts.remove(0);
    }
    while parts.last().is_some_and(|t| marker(t)) {
        parts.pop();
    }
    parts.join("-")
}

/// The bytes of a model, every shard counted.
pub fn total_size(path: &str) -> Option<u64> {
    let shards = gguf::split_siblings(Path::new(path));
    if shards.is_empty() {
        return std::fs::metadata(path).ok().map(|m| m.len());
    }
    shards.iter().map(|p| std::fs::metadata(p).ok().map(|m| m.len())).sum()
}

/// A head must describe the same model, or the server aborts once it starts drafting.
pub fn mtp_head_matches(head: &str, model: &str) -> bool {
    if let (Some(h), Some(b)) = (gguf_string("general.architecture", head), gguf_string("general.architecture", model)) {
        if h != b && h != format!("{b}_assistant") {
            return false;
        }
    }
    for key in ["embedding_length", "vocab_size"] {
        if let (Some(h), Some(b)) = (gguf_u32(key, head), gguf_u32(key, model)) {
            if h != b {
                return false;
            }
        }
    }
    if gguf_u32("nextn_predict_layers", head).is_some() || gguf_string("general.architecture", head).is_some() {
        if let (Some(hs), Some(bs)) = (total_size(head), total_size(model)) {
            if hs > bs / 2 {
                return false;
            }
        }
    }
    gguf_u32("nextn_predict_layers", head).is_none_or(|l| l >= 1)
}

/// The MTP head of a model, beside it or in an `MTP/` folder; `None` when several match.
pub fn mtp_draft_path(model: &str) -> Option<String> {
    if model.is_empty() || is_draft(model) {
        return None;
    }
    let dir = dir_of(model);
    let model_stem = mtp_stem(&name_of(Path::new(model)));
    let mut files = list_dir(&dir).unwrap_or_default();
    for sub in ["MTP", "mtp"] {
        let d = dir.join(sub);
        if d.is_dir() {
            files.extend(list_dir(&d).unwrap_or_default());
        }
    }
    let candidates: Vec<PathBuf> = files
        .into_iter()
        .filter(|f| {
            if !ext_is_gguf(f) || f.to_string_lossy() == model {
                return false;
            }
            let n = name_of(f).to_lowercase();
            let looks = n.starts_with("mtp-") || n.contains(".mtp.") || n.contains("-mtp-") || n.ends_with("-mtp.gguf") || n.contains("nextn");
            if !looks {
                return false;
            }
            let stem = mtp_stem(&name_of(f));
            (stem == model_stem || model_stem.starts_with(&stem) || stem.starts_with(&model_stem)) && mtp_head_matches(&f.to_string_lossy(), model)
        })
        .collect();
    let exact: Vec<&PathBuf> = candidates.iter().filter(|c| mtp_stem(&name_of(c)) == model_stem).collect();
    let pool: Vec<&PathBuf> = if exact.is_empty() { candidates.iter().collect() } else { exact };
    if pool.len() > 1 {
        return None;
    }
    pool.first().map(|p| p.to_string_lossy().into_owned())
}

/// Draft width for this model on this card: Flash-Next keeps 2; 64-lane cards 1; RDNA 2; others the engine's.
pub fn mtp_draft_width(model: &str, gpu_arch: Option<&str>) -> Option<i64> {
    if gguf_string("general.architecture", model).as_deref() == Some("qwen4exp") {
        return Some(2);
    }
    match gpu_arch? {
        "GCN / Vega" => Some(1),
        a if a.starts_with("RDNA") => Some(2),
        _ => None,
    }
}

pub fn mtp_draft_width_args(model: &str, gpu_arch: Option<&str>) -> Vec<String> {
    mtp_draft_width(model, gpu_arch).map(|n| vec!["--spec-draft-n-max".into(), n.to_string()]).unwrap_or_default()
}

pub const MTP_SAMPLING_ARGS: [&str; 2] = ["--spec-draft-sampling", "probabilistic"];

pub fn dflash_draft_path(model: &str) -> Option<String> {
    if model.is_empty() {
        return None;
    }
    let p = dir_of(model).join(format!("{}.dflash.gguf", stem_of(model)));
    p.exists().then(|| p.to_string_lossy().into_owned())
}

/// Auto drafts only on a full-GPU plan: a MoE with host experts verifies slower.
pub fn dflash_auto_eligible(is_moe: bool, ncmoe: i64) -> bool {
    !(is_moe && ncmoe > 0)
}

// ---- the settings themselves ----

impl ServerSettings {
    pub fn wants_split(&self) -> bool {
        self.multi_gpu || self.gpu_list.len() >= 2
    }
    pub fn is_splitting(&self) -> bool {
        self.wants_split() && self.placement != ModelPlacement::ExpertTier
    }
    pub fn uses_gpus(&self) -> bool {
        self.placement != ModelPlacement::Host
    }
    pub fn effective_ngl(&self) -> i64 {
        if self.uses_gpus() { self.ngl } else { 0 }
    }
    pub fn manual_full_gpu(&self) -> bool {
        self.dynamic_moe_enabled && self.execution_mode == "full"
    }
    pub fn ngl_argument(&self) -> String {
        let n = self.effective_ngl();
        if n >= 0 {
            n.to_string()
        } else if self.manual_full_gpu() {
            "all".into()
        } else {
            "auto".into()
        }
    }
    pub fn effective_fa_amd(&self) -> bool {
        self.fa_amd
    }
    pub fn tensor_split_limit(&self) -> Option<i64> {
        tensor_split_limit(&self.model_path)
    }

    pub fn split_device_count(&self, ctx: &LaunchContext) -> i64 {
        if self.gpu_list.len() >= 2 {
            return self.gpu_list.len() as i64;
        }
        if !self.multi_gpu {
            return 1;
        }
        let gpus = ctx.gpus();
        let discrete = gpus.iter().filter(|g| !g.is_integrated).count() as i64;
        let limit = if discrete > 0 { discrete } else { gpus.len() as i64 };
        2.max(if self.multi_gpu_count > 0 { self.multi_gpu_count.min(limit) } else { limit })
    }

    pub fn effective_split_mode(&self, ctx: &LaunchContext) -> &'static str {
        let allowed = self.tensor_split_limit().is_none_or(|l| self.split_device_count(ctx) <= l);
        if self.split_mode == "tensor" && allowed { "tensor" } else { "layer" }
    }

    pub fn effective_split_group_size(&self, ctx: &LaunchContext) -> Option<i64> {
        let n = self.split_device_count(ctx);
        let g = self.split_group_size;
        (g > 1 && g < n && n % g == 0).then_some(g)
    }

    pub fn tensor_split_downgraded(&self, ctx: &LaunchContext) -> bool {
        self.split_mode == "tensor" && self.is_splitting() && self.effective_split_mode(ctx) == "layer"
    }

    pub fn model_spec(&self) -> Option<ModelSpec> {
        if self.model_path.is_empty() {
            return None;
        }
        let bytes = file_size(&self.model_path);
        (bytes > 0).then(|| catalog::spec_for_path(&self.model_path, bytes, model_is_moe(&self.model_path)))
    }

    pub fn launch_kv(&self) -> (String, String) {
        if self.manual_full_gpu() {
            let kv = if self.auto_kv_mode == "auto" { "f16".to_owned() } else { self.auto_kv_mode.clone() };
            return (kv.clone(), kv);
        }
        (self.cache_type_k.clone(), self.cache_type_v.clone())
    }

    fn kv_scale(&self) -> f64 {
        let (k, v) = self.launch_kv();
        (estimator::kv_type_scale(&k) + estimator::kv_type_scale(&v)) / 2.0
    }

    /// The placement the rule asks for on this hardware (see the 0.2 notes: host for a dense model the cards
    /// cannot hold, the expert tier for such a MoE model).
    pub fn resolve_placement(&self, ctx: &LaunchContext) -> ModelPlacement {
        if self.router_mode || self.manual_full_gpu() {
            return ModelPlacement::Card;
        }
        let Some(spec) = self.model_spec() else { return ModelPlacement::Card };
        let hw = &ctx.hardware;
        let budget = estimator::usable_vram(hw, self.wants_split(), self.split_device_count(ctx));
        if !estimator::prefers_host_placement(&spec, hw, self.ctx, self.kv_scale(), Some(budget)) {
            return ModelPlacement::Card;
        }
        if spec.is_moe { ModelPlacement::ExpertTier } else { ModelPlacement::Host }
    }

    pub fn uses_auto_plan(&self, _ctx: &LaunchContext) -> bool {
        if self.placement == ModelPlacement::ExpertTier && !self.router_mode {
            return true;
        }
        self.dynamic_moe_enabled
            && (self.execution_mode == "auto" || self.execution_mode == "dmoe")
            && !self.router_mode
            && !self.is_splitting()
            && self.uses_gpus()
            && model_is_moe(&self.model_path)
    }

    pub fn kv_needs_flash_attention(&self, ctx: &LaunchContext) -> bool {
        let (k, v) = self.launch_kv();
        self.uses_auto_plan(ctx) || k != "f16" || v != "f16"
    }

    pub fn selected_gpu_indices(&self, ctx: &LaunchContext) -> BTreeSet<i64> {
        let gpus = ctx.gpus();
        if self.gpu_list.len() >= 2 {
            return self.gpu_list.iter().copied().collect();
        }
        if self.multi_gpu {
            let eligible: Vec<&GpuDevice> = gpus.iter().filter(|g| !g.is_integrated).collect();
            let pool: Vec<&GpuDevice> = if eligible.is_empty() { gpus.iter().collect() } else { eligible };
            let count = if self.multi_gpu_count > 0 { (self.multi_gpu_count as usize).min(pool.len()) } else { pool.len() };
            return pool.iter().take(count).map(|g| g.index).collect();
        }
        if self.gpu_index >= 0 {
            return [self.gpu_index].into();
        }
        first_max_by(gpus.iter().filter(|g| !g.is_integrated), |g| g.vram_mb)
            .or_else(|| first_max_by(gpus.iter(), |g| g.vram_mb))
            .map(|g| [g.index].into())
            .unwrap_or_default()
    }

    /// The architecture shared by every card the server runs on, `None` when they differ.
    pub fn selected_gpu_architecture(&self, ctx: &LaunchContext) -> Option<&'static str> {
        let idx = self.selected_gpu_indices(ctx);
        let archs: BTreeSet<&'static str> =
            ctx.gpus().iter().filter(|g| idx.contains(&g.index)).map(|g| gpu_arch::architecture(&g.name).unwrap_or("")).collect();
        if archs.len() == 1 {
            archs.into_iter().next().filter(|a| !a.is_empty())
        } else {
            None
        }
    }

    pub fn fit_target_arguments(&self, ctx: &LaunchContext) -> Vec<String> {
        if self.ngl_argument() != "auto" {
            return vec![];
        }
        let idx = self.selected_gpu_indices(ctx);
        let vram = ctx.gpus().iter().filter(|g| idx.contains(&g.index)).map(|g| g.vram_mb).max().unwrap_or(0);
        vec!["--fit-target".into(), launch::effective_vram_reserve_mb(self.vram_reserve_mb, vram).to_string()]
    }

    /// The lowered context of a card launch whose KV cache would overcommit the cards (ticket 75).
    pub fn card_fit(&self, ctx: &LaunchContext) -> Option<CardFit> {
        if self.placement != ModelPlacement::Card || self.router_mode || self.uses_auto_plan(ctx) || !self.uses_gpus() {
            return None;
        }
        let spec = self.model_spec()?;
        let idx = self.selected_gpu_indices(ctx);
        let per_card = ctx.gpus().iter().filter(|g| idx.contains(&g.index)).map(|g| g.vram_mb).min().filter(|&v| v > 0)?;
        let devices = if self.wants_split() { self.split_device_count(ctx) } else { 1 };
        let fitted = estimator::card_fit_ctx(&spec, per_card, devices, self.ctx, self.kv_scale());
        (fitted < self.ctx).then(|| CardFit { ctx: fitted, devices, per_card_mb: per_card, kv: self.launch_kv().0 })
    }

    pub fn effective_ubatch(&self, ctx: &LaunchContext) -> Option<i64> {
        if !self.router_mode && !model_is_moe(&self.model_path) {
            if !(self.placement == ModelPlacement::Card && self.uses_gpus()) {
                return None;
            }
            let c = self.card_fit(ctx).map_or(self.ctx, |f| f.ctx);
            return Some(dense_card_ubatch_for_model(&self.model_path, c));
        }
        (self.ubatch > 0).then_some(self.ubatch)
    }

    pub fn default_template_kwargs(&self) -> Option<String> {
        match self.default_reasoning.as_str() {
            "off" => Some(r#"{"enable_thinking":false}"#.into()),
            r @ ("low" | "medium" | "high") => Some(format!(r#"{{"enable_thinking":true,"reasoning_effort":"{r}"}}"#)),
            _ => None,
        }
    }

    /// Layer counts per GPU that even out bytes rather than layers once `--n-cpu-moe` empties the first experts.
    pub fn layer_balanced_tensor_split(&self, ctx: &LaunchContext) -> Option<Vec<i64>> {
        if !(self.is_splitting() && self.effective_split_mode(ctx) == "layer" && self.ncmoe > 0) {
            return None;
        }
        let devices = self.split_device_count(ctx) as usize;
        if devices < 2 {
            return None;
        }
        let flags = gguf::tensor_flags(Path::new(&self.model_path));
        let (expert, other) = (flags.expert_bytes_per_layer as f64, flags.other_bytes_per_layer as f64);
        let blocks = gguf_u32("block_count", &self.model_path)? as usize;
        if !(expert > 0.0 && other > 0.0 && blocks >= devices) {
            return None;
        }
        let weights: Vec<f64> = (0..blocks).map(|i| if (i as i64) < self.ncmoe { other } else { other + expert }).collect();
        let target = weights.iter().sum::<f64>() / devices as f64;
        let mut counts = vec![0i64; devices];
        let (mut dev, mut acc) = (0usize, 0.0);
        for (il, w) in weights.iter().enumerate() {
            let must_advance = blocks - il == devices - dev;
            if dev < devices - 1 && (must_advance || (acc + w / 2.0 > target && counts[dev] > 0)) {
                dev += 1;
                acc = 0.0;
            }
            counts[dev] += 1;
            acc += w;
        }
        counts.iter().all(|&c| c > 0).then_some(counts)
    }

    pub fn extra_arg_tokens(&self, ctx: &LaunchContext) -> (BTreeMap<String, String>, Vec<String>) {
        let per_model = ctx.prefs.extra_args.get(&self.model_path).map(String::as_str).unwrap_or("");
        launch::extra_arg_tokens(&self.extra_args, per_model)
    }

    /// The KV layout a saved slot restores into; a quant or vision change starts cold instead of failing.
    pub fn slot_cache_dir(&self, ctx: &LaunchContext) -> PathBuf {
        let sig = format!(
            "{}-{}{}",
            sanitized_kv(Some(&self.cache_type_k), "f16"),
            sanitized_kv(Some(&self.cache_type_v), "f16"),
            if self.load_vision { "-v" } else { "" }
        );
        ctx.app_support.join("slots").join(self.port.to_string()).join(sig)
    }

    pub fn plan_file(&self, ctx: &LaunchContext) -> PathBuf {
        ctx.app_support.join("plans").join(format!("plan-{}.json", self.port))
    }

    pub fn router_preset_path(&self, ctx: &LaunchContext) -> PathBuf {
        ctx.app_support.join("router").join(format!("preset-{}.ini", self.port))
    }

    pub fn dflash_memory_plan(&self, ctx: &LaunchContext, model: &str, draft: &str, ncmoe: i64, honor_reserve: bool) -> Option<DflashMemoryPlan> {
        let idx = self.selected_gpu_indices(ctx);
        let selected: Vec<&GpuDevice> = ctx.gpus().iter().filter(|g| idx.contains(&g.index)).collect();
        if selected.is_empty() {
            return None;
        }
        let base_bytes = std::fs::metadata(model).ok()?.len() as f64;
        let draft_bytes = std::fs::metadata(draft).ok()?.len() as f64;
        let base_layers = gguf_u32("block_count", model).unwrap_or(0) as i64;
        let draft_layers = gguf_u32("block_count", draft).unwrap_or(0) as i64;
        if base_layers <= 0 || draft_layers <= 0 {
            return None;
        }
        let heads_kv = gguf_u32("attention.head_count_kv", draft).unwrap_or(0) as f64;
        let key_len = gguf_u32("attention.key_length", draft).unwrap_or(0) as f64;
        let value_len = gguf_u32("attention.value_length", draft).unwrap_or(0) as f64;
        if !(heads_kv > 0.0 && key_len > 0.0 && value_len > 0.0) {
            return None;
        }
        let draft_kv = draft_layers as f64 * heads_kv * (key_len + value_len) * (34.0 / 32.0);
        let main_scale = (estimator::kv_type_scale(&self.cache_type_k) + estimator::kv_type_scale(&self.cache_type_v)) / 2.0;
        let vram_gb = selected.iter().map(|g| g.vram_mb).sum::<i64>() as f64 / 1024.0;
        let reserve_gb = if honor_reserve {
            selected.iter().map(|g| launch::effective_vram_reserve_mb(self.vram_reserve_mb, g.vram_mb)).sum::<i64>() as f64 / 1024.0
        } else {
            0.0
        };
        Some(dflash_plan(vram_gb, reserve_gb, base_bytes / GIB, base_layers, ncmoe, self.ctx, main_scale, draft_bytes / GIB, draft_layers + 1, draft_kv))
    }

    fn dflash_selection(&self, ctx: &LaunchContext, model: &str, ncmoe: i64) -> Option<(String, i64)> {
        let draft = dflash_draft_path(model)?;
        match ctx.prefs.dflash_mode(model) {
            DflashMode::Off => None,
            DflashMode::Auto => {
                if !dflash_auto_eligible(model_is_moe(model), ncmoe) {
                    return None;
                }
                let layers = self.dflash_memory_plan(ctx, model, &draft, ncmoe, true)?.gpu_layers?;
                Some((draft, layers))
            }
            DflashMode::Forced => {
                let layers = self.dflash_memory_plan(ctx, model, &draft, ncmoe, false).and_then(|p| p.gpu_layers).unwrap_or(0);
                Some((draft, layers))
            }
        }
    }

    pub fn repeatable_answers_env(&self, ctx: &LaunchContext, user_env: &BTreeMap<String, String>) -> Option<String> {
        if let Some(u) = user_env.get("XEON_DMOE_REPEATABLE") {
            return Some(u.clone());
        }
        let ok = !self.router_mode
            && self.uses_auto_plan(ctx)
            && self.planned_mode.as_deref() != Some("full_gpu")
            && ctx.prefs.repeatable_answers.contains(&self.model_path);
        ok.then(|| "1".into())
    }

    /// The engine command line (without the binary).
    pub fn arguments(&self, ctx: &LaunchContext) -> Vec<String> {
        if self.router_mode {
            return self.router_arguments(ctx);
        }
        let auto_plan = self.uses_auto_plan(ctx);
        let fa = if self.kv_needs_flash_attention(ctx) {
            "1".to_owned()
        } else if self.effective_fa_amd() {
            "auto".to_owned()
        } else {
            self.flash_attn.clone()
        };
        let s = |v: &str| v.to_owned();
        let mut a: Vec<String> = vec![
            s("-m"), self.model_path.clone(),
            s("-ngl"), self.ngl_argument(),
            s("-c"), self.card_fit(ctx).map_or(self.ctx, |f| f.ctx).to_string(),
            s("-t"), self.threads.to_string(),
            s("-fa"), fa,
            s("--host"), s(if self.local_network_discovery { "0.0.0.0" } else { "127.0.0.1" }),
            s("--port"), self.port.to_string(),
        ];
        a.extend(self.fit_target_arguments(ctx));
        let plan_owns_memory = auto_plan || self.manual_full_gpu();
        if self.ncmoe > 0 && !plan_owns_memory && self.uses_gpus() {
            a.extend([s("--n-cpu-moe"), self.ncmoe.to_string()]);
        }
        if self.placement == ModelPlacement::Host
            && prompt_offload_card(self.placement, model_is_moe(&self.model_path), ctx.gpus(), &ctx.excluded_cards).0.is_none()
        {
            a.push(s("--no-op-offload"));
        }
        if !auto_plan {
            if let Some(ub) = self.effective_ubatch(ctx) {
                a.extend([s("--ubatch-size"), ub.to_string(), s("--batch-size"), ub.to_string()]);
            }
        }
        if auto_plan {
            a.extend([s("--dynamic-moe"), s("on")]);
        }
        if let Some(mode) = launch::load_mode(self.no_mmap, self.mlock) {
            a.extend([s("--load-mode"), s(mode)]);
        }
        let mmproj = if self.load_vision { mmproj_path(&self.model_path, &ctx.prefs) } else { None };
        if let Some(p) = &mmproj {
            a.extend([s("--mmproj"), p.clone()]);
            if projector_needs_cpu(p, ctx.gpus()) {
                a.push(s("--no-mmproj-offload"));
            }
            if self.image_max_tokens > 0 {
                a.extend([s("--image-max-tokens"), self.image_max_tokens.to_string()]);
            }
        }
        if self.jinja || mmproj.is_some() {
            a.push(s("--jinja"));
        }
        a.push(s("--no-reasoning-preserve"));
        if !auto_plan {
            let (k, v) = self.launch_kv();
            if k != "f16" {
                a.extend([s("-ctk"), k]);
            }
            if v != "f16" {
                a.extend([s("-ctv"), v]);
            }
        }
        a.push(s("--metrics"));
        a.extend([s("--cache-ram"), self.cache_ram.to_string()]);
        if self.cache_reuse && mmproj.is_none() {
            a.extend([s("--cache-reuse"), s("256")]);
        }
        if self.parallel_slots > 0 {
            a.extend([s("--parallel"), self.parallel_slots.to_string()]);
        }
        if self.parallel_slots > 1 && !self.separate_kv {
            a.push(s("--kv-unified"));
        }
        if self.is_splitting() && self.uses_gpus() {
            a.extend([s("--split-mode"), s(self.effective_split_mode(ctx))]);
        }
        if self.uses_gpus() {
            if let Some(counts) = self.layer_balanced_tensor_split(ctx) {
                a.extend([s("--tensor-split"), counts.iter().map(i64::to_string).collect::<Vec<_>>().join(",")]);
            }
        }
        if self.embeddings {
            a.push(s("--embeddings"));
        }
        let has_jinja = |a: &Vec<String>| a.iter().any(|x| x == "--jinja");
        if self.agent_tools_enabled {
            if !has_jinja(&a) {
                a.push(s("--jinja"));
            }
            a.extend([s("--tools"), s("all")]);
            if !self.tools_runtime.is_empty() {
                a.extend([s("--tools-runtime"), self.tools_runtime.clone()]);
            }
        }
        let sympy = ctx.tools.server_arguments(self.sympy_enabled, self.scientific_enabled, self.math_agent_enabled);
        if !sympy.is_empty() {
            if !has_jinja(&a) {
                a.push(s("--jinja"));
            }
            a.extend(sympy);
        }
        if self.ui_mcp_proxy {
            a.push(s("--ui-mcp-proxy"));
        }
        if self.persist_cache && self.effective_fa_amd() {
            a.extend([s("--slot-save-path"), self.slot_cache_dir(ctx).to_string_lossy().into_owned()]);
        }
        if self.reasoning_inline {
            a.extend([s("--reasoning-format"), s("none")]);
        }
        if let Some(k) = self.default_template_kwargs() {
            a.extend([s("--chat-template-kwargs"), k]);
        }
        if self.default_max_tokens > 0 {
            a.extend([s("-n"), self.default_max_tokens.to_string()]);
        }
        if self.api_key_enabled {
            a.extend([s("--api-key"), ctx.keychain.api_key()]);
        }
        let model = &self.model_path;
        let draft_allowed = self.uses_gpus() && (!auto_plan || self.planned_mode.as_deref() == Some("full_gpu"));
        let dflash = if draft_allowed { self.dflash_selection(ctx, model, self.ncmoe) } else { None };
        if let Some((draft, ngld)) = dflash {
            a.extend([s("-md"), draft, s("--spec-type"), s("draft-dflash"), s("-ngld"), ngld.to_string(), s("-ctkd"), s("q8_0"), s("-ctvd"), s("q8_0")]);
        } else if let Some(draft) = ctx.prefs.mtp_enabled(model).then(|| mtp_draft_path(model)).flatten() {
            a.extend([s("-md"), draft, s("--spec-type"), s("draft-mtp")]);
            a.extend(MTP_SAMPLING_ARGS.map(s));
            a.extend(mtp_draft_width_args(model, self.selected_gpu_architecture(ctx)));
        } else if ctx.prefs.mtp_enabled(model) && model_has_mtp(model) {
            a.extend([s("--spec-type"), s("draft-mtp")]);
            a.extend(MTP_SAMPLING_ARGS.map(s));
            a.extend(mtp_draft_width_args(model, self.selected_gpu_architecture(ctx)));
        } else if ctx.prefs.context_draft.contains(model) {
            a.extend([s("--spec-type"), s("ngram-simple")]);
            if auto_plan && self.planned_mode.as_deref() != Some("full_gpu") {
                a.extend([s("--spec-ngram-simple-size-m"), s("7"), s("--spec-ngram-simple-size-n"), s("7")]);
            }
        }
        a.extend(ctx.chat_ui_args.iter().cloned());
        a.extend(self.extra_arg_tokens(ctx).1);
        a
    }

    fn router_arguments(&self, ctx: &LaunchContext) -> Vec<String> {
        let s = |v: &str| v.to_owned();
        let mut a = vec![
            s("--models-preset"), self.router_preset_path(ctx).to_string_lossy().into_owned(),
            s("--models-max"), self.router_models_max.to_string(),
            s("--models-autoload"),
            s("--host"), s(if self.local_network_discovery { "0.0.0.0" } else { "127.0.0.1" }),
            s("--port"), self.port.to_string(),
            s("--metrics"),
        ];
        if self.agent_tools_enabled {
            a.extend([s("--jinja"), s("--tools"), s("all")]);
            if !self.tools_runtime.is_empty() {
                a.extend([s("--tools-runtime"), self.tools_runtime.clone()]);
            }
        }
        let sympy = ctx.tools.server_arguments(self.sympy_enabled, self.scientific_enabled, self.math_agent_enabled);
        if !sympy.is_empty() {
            if !a.iter().any(|x| x == "--jinja") {
                a.push(s("--jinja"));
            }
            a.extend(sympy);
        }
        if self.ui_mcp_proxy {
            a.push(s("--ui-mcp-proxy"));
        }
        if self.api_key_enabled {
            a.extend([s("--api-key"), ctx.keychain.api_key()]);
        }
        a.extend(ctx.chat_ui_args.iter().cloned());
        a.extend(self.extra_arg_tokens(ctx).1);
        a
    }

    /// The router writes one entry per model with one context; a model that caches more per token gets less.
    pub fn router_ctx(&self, ctx: &LaunchContext, path: &str, ncmoe: i64) -> i64 {
        let kv_per_token = ModelSpec::kv_bytes_per_token_at(Path::new(path)) * estimator::kv_type_scale(&self.cache_type_k);
        let requested = self.ctx;
        if !(kv_per_token > 0.0 && requested > 2048) {
            return requested;
        }
        let vram = ctx.gpus().iter().map(|g| g.vram_mb).max().unwrap_or(0);
        if vram <= 0 {
            return requested;
        }
        let budget = (vram - launch::effective_vram_reserve_mb(self.vram_reserve_mb, vram)) as f64 / 1024.0;
        let weights = file_size(path) as f64 / GIB * if ncmoe > 0 { 0.45 } else { 1.0 };
        let mut v = requested;
        while v > 2048 && weights + 0.9 + kv_per_token * v as f64 / GIB > budget {
            v /= 2;
        }
        v
    }

    /// The router's `--models-preset` INI: one section per model. A clashing alias gets a suffix from a stable
    /// hash of the path (the 0.2 app used Swift's per-process `hashValue`, so its suffixes changed every run).
    pub fn router_preset_ini(&self, ctx: &LaunchContext, model_paths: &[String], ncmoe_by_path: &BTreeMap<String, i64>) -> String {
        let fa = if self.kv_needs_flash_attention(ctx) {
            "on".to_owned()
        } else if self.effective_fa_amd() {
            "auto".to_owned()
        } else {
            self.flash_attn.clone()
        };
        let mut seen = BTreeSet::new();
        let mut sections = vec![];
        let mut paths = model_paths.to_vec();
        paths.sort();
        for path in &paths {
            let mut alias = launch::router_alias(path);
            if seen.contains(&alias) {
                alias = format!("{alias}-{}", fnv1a(path) % 1000);
            }
            seen.insert(alias.clone());
            let ncmoe = ncmoe_by_path.get(path).copied().unwrap_or(0);
            let mut l = vec![
                format!("[{alias}]"),
                format!("model = {path}"),
                format!("n-gpu-layers = {}", self.ngl_argument()),
                format!("ctx-size = {}", self.router_ctx(ctx, path, ncmoe)),
                format!("threads = {}", self.threads),
                format!("flash-attn = {fa}"),
            ];
            if let Some(t) = self.fit_target_arguments(ctx).last() {
                l.push(format!("fit-target = {t}"));
            }
            if ncmoe > 0 {
                l.push(format!("n-cpu-moe = {ncmoe}"));
            }
            if let Some(m) = launch::load_mode(self.no_mmap, self.mlock) {
                l.push(format!("load-mode = {m}"));
            }
            let mmproj = if self.load_vision { mmproj_path(path, &ctx.prefs) } else { None };
            if let Some(p) = &mmproj {
                l.push(format!("mmproj = {p}"));
                if projector_needs_cpu(p, ctx.gpus()) {
                    l.push("mmproj-offload = false".into());
                }
                if self.image_max_tokens > 0 {
                    l.push(format!("image-max-tokens = {}", self.image_max_tokens));
                }
            }
            if self.jinja || mmproj.is_some() {
                l.push("jinja = true".into());
            }
            l.push("reasoning-preserve = false".into());
            if self.cache_type_k != "f16" {
                l.push(format!("cache-type-k = {}", self.cache_type_k));
            }
            if self.cache_type_v != "f16" {
                l.push(format!("cache-type-v = {}", self.cache_type_v));
            }
            l.push(format!("cache-ram = {}", self.cache_ram));
            if self.cache_reuse && mmproj.is_none() {
                l.push("cache-reuse = 256".into());
            }
            if self.parallel_slots > 0 {
                l.push(format!("parallel = {}", self.parallel_slots));
            }
            if self.parallel_slots > 1 && !self.separate_kv {
                l.push("kv-unified = true".into());
            }
            if self.is_splitting() {
                l.push(format!("split-mode = {}", self.effective_split_mode(ctx)));
            }
            if self.persist_cache && self.effective_fa_amd() {
                l.push(format!("slot-save-path = {}", self.slot_cache_dir(ctx).join(&alias).to_string_lossy()));
            }
            if self.reasoning_inline {
                l.push("reasoning-format = none".into());
            }
            if let Some(k) = self.default_template_kwargs() {
                l.push(format!("chat-template-kwargs = {k}"));
            }
            if self.default_max_tokens > 0 {
                l.push(format!("n-predict = {}", self.default_max_tokens));
            }
            let arch = self.selected_gpu_architecture(ctx);
            if let Some((draft, ngld)) = self.dflash_selection(ctx, path, ncmoe) {
                l.extend([
                    format!("model-draft = {draft}"),
                    "spec-type = draft-dflash".into(),
                    format!("gpu-layers-draft = {ngld}"),
                    "cache-type-k-draft = q8_0".into(),
                    "cache-type-v-draft = q8_0".into(),
                ]);
            } else if let Some(draft) = ctx.prefs.mtp_enabled(path).then(|| mtp_draft_path(path)).flatten() {
                l.extend([format!("model-draft = {draft}"), "spec-type = draft-mtp".into(), "spec-draft-sampling = probabilistic".into()]);
                if let Some(n) = mtp_draft_width(path, arch) {
                    l.push(format!("spec-draft-n-max = {n}"));
                }
            } else if ctx.prefs.mtp_enabled(path) && model_has_mtp(path) {
                l.extend(["spec-type = draft-mtp".into(), "spec-draft-sampling = probabilistic".into()]);
                if let Some(n) = mtp_draft_width(path, arch) {
                    l.push(format!("spec-draft-n-max = {n}"));
                }
            } else if ctx.prefs.context_draft.contains(path) {
                l.push("spec-type = ngram-simple".into());
                if ncmoe > 0 {
                    l.extend(["spec-ngram-simple-size-m = 7".into(), "spec-ngram-simple-size-n = 7".into()]);
                }
            }
            sections.push(l.join("\n"));
        }
        sections.join("\n\n") + "\n"
    }

    /// The engine's complete environment.
    pub fn environment(&self, ctx: &LaunchContext) -> BTreeMap<String, String> {
        let mut env = ctx.inherited_env.clone();
        env.extend(ctx.tools.engine_environment());
        env.insert("PATH".into(), ctx.merged_path.clone());
        env.insert("XEON_APP_VERSION".into(), ctx.app_version.clone());
        if self.vram_reserve_mb > 0 {
            env.insert("GGML_METAL_VRAM_RESERVE_MB".into(), self.vram_reserve_mb.to_string());
        }
        let gpus = ctx.gpus();
        let excluded = &ctx.excluded_cards;
        let healthy: Vec<&GpuDevice> = gpus.iter().filter(|g| !excluded.contains(&g.index)).collect();
        let uses = self.uses_gpus();
        if uses && !excluded.is_empty() {
            for k in ["GGML_METAL_DEVICES", "GGML_METAL_DEVICE_LIST", "GGML_METAL_DEVICE_INDEX"] {
                env.remove(k);
            }
        }
        let set = |env: &mut BTreeMap<String, String>, k: &str, v: String| {
            env.insert(k.to_owned(), v);
        };
        if self.placement == ModelPlacement::ExpertTier {
            if excluded.is_empty() {
                if self.gpu_index >= 0 {
                    set(&mut env, "GGML_METAL_DEVICE_INDEX", self.gpu_index.to_string());
                } else if let Some(c) = expert_tier_card(&ctx.vram) {
                    set(&mut env, "GGML_METAL_DEVICE_INDEX", c.to_string());
                }
            } else if self.gpu_index >= 0 && !excluded.contains(&self.gpu_index) {
                set(&mut env, "GGML_METAL_DEVICE_INDEX", self.gpu_index.to_string());
            } else if let Some(c) = expert_tier_card(
                &ctx.vram.iter().copied().filter(|s| !excluded.contains(&s.id) && healthy.iter().any(|g| g.index == s.id)).collect::<Vec<_>>(),
            ) {
                set(&mut env, "GGML_METAL_DEVICE_INDEX", c.to_string());
            } else if let Some(c) = healthy.iter().find(|g| !g.is_integrated).or(healthy.first()) {
                set(&mut env, "GGML_METAL_DEVICE_INDEX", c.index.to_string());
            }
        } else if uses && !excluded.is_empty() {
            let mut chosen: Vec<i64> = vec![];
            if self.gpu_list.len() >= 2 {
                chosen = self.gpu_list.iter().copied().filter(|i| !excluded.contains(i)).collect();
            } else if self.multi_gpu {
                let pool: Vec<&&GpuDevice> = healthy.iter().filter(|g| !g.is_integrated).collect();
                let candidates: Vec<&GpuDevice> = if pool.is_empty() { healthy.clone() } else { pool.into_iter().copied().collect() };
                let requested = if self.multi_gpu_count > 0 { (self.multi_gpu_count as usize).min(candidates.len()) } else { candidates.len() };
                let n = candidates.len().min(2.max(requested));
                chosen = candidates.iter().take(n).map(|g| g.index).collect();
            } else if self.gpu_index >= 0 && !excluded.contains(&self.gpu_index) {
                chosen = vec![self.gpu_index];
            }
            if chosen.is_empty() {
                chosen = healthy.iter().find(|g| !g.is_integrated).or(healthy.first()).map(|g| vec![g.index]).unwrap_or_default();
            }
            if chosen.len() >= 2 {
                set(&mut env, "GGML_METAL_DEVICE_LIST", chosen.iter().map(i64::to_string).collect::<Vec<_>>().join(","));
            } else if let Some(one) = chosen.first() {
                set(&mut env, "GGML_METAL_DEVICE_INDEX", one.to_string());
            }
        } else if uses && self.gpu_list.len() >= 2 {
            set(&mut env, "GGML_METAL_DEVICE_LIST", self.gpu_list.iter().map(i64::to_string).collect::<Vec<_>>().join(","));
        } else if uses && self.multi_gpu {
            let discrete = gpus.iter().filter(|g| !g.is_integrated).count() as i64;
            let limit = if discrete > 0 { discrete } else { gpus.len() as i64 };
            let n = if self.multi_gpu_count > 0 { self.multi_gpu_count.min(limit) } else { limit };
            set(&mut env, "GGML_METAL_DEVICES", 2.max(n).to_string());
        } else if uses && self.gpu_index >= 0 {
            set(&mut env, "GGML_METAL_DEVICE_INDEX", self.gpu_index.to_string());
        } else if self.placement == ModelPlacement::Host {
            if let Some(card) = prompt_offload_card(self.placement, model_is_moe(&self.model_path), gpus, excluded).0 {
                env.remove("GGML_METAL_DEVICES");
                env.remove("GGML_METAL_DEVICE_LIST");
                set(&mut env, "GGML_METAL_DEVICE_INDEX", card.to_string());
            }
        }
        let splitting_list = self.gpu_list.len() >= 2;
        let selected_external = uses
            && !self.multi_gpu
            && !splitting_list
            && self.gpu_index >= 0
            && gpus.iter().find(|g| g.index == self.gpu_index).is_some_and(|g| g.is_external);
        let external_in_split = uses
            && ((self.multi_gpu && !splitting_list && gpus.iter().any(|g| g.is_external))
                || (splitting_list && gpus.iter().any(|g| self.gpu_list.contains(&g.index) && g.is_external)));
        if self.force_private_buffers || selected_external || external_in_split {
            set(&mut env, "GGML_METAL_SHARED_BUFFERS_DISABLE", "1".into());
        }
        if self.effective_fa_amd() {
            set(&mut env, "XEON_FA_AMD", "1".into());
            env.remove("XEON_FA_AMD_DISABLE");
        } else {
            set(&mut env, "XEON_FA_AMD_DISABLE", "1".into());
        }
        let tensor = uses && self.is_splitting() && self.effective_split_mode(ctx) == "tensor";
        if self.mgpu_peer && tensor && ctx.peer_bridge_available() {
            set(&mut env, "XEON_MGPU_PEER", "1".into());
        }
        if self.mgpu_events && tensor {
            set(&mut env, "XEON_MGPU_EVENTS", "1".into());
        }
        if uses && self.effective_split_mode(ctx) == "tensor" {
            if let Some(g) = self.effective_split_group_size(ctx) {
                set(&mut env, "XEON_MGPU_TENSOR_GROUP", g.to_string());
                set(&mut env, "XEON_MTL_QUEUE_DEPTH", "256".into());
            }
        }
        if tensor && self.dflash_selection(ctx, &self.model_path, self.ncmoe).is_some() {
            set(&mut env, "XEON_MIRROR_OUTPUT_HEAD", "1".into());
        }
        if self.uses_auto_plan(ctx) {
            if self.plan_without_dmoe {
                set(&mut env, "XEON_AUTO", "nodmoe".into());
            } else if self.execution_mode == "dmoe" {
                set(&mut env, "XEON_AUTO", "dmoe".into());
            }
            set(&mut env, "XEON_AUTO_KV", self.auto_kv_mode.clone());
            if self.auto_kv_mode == "auto" && !ctx.apple_silicon && model_supports_turbo_kv(&self.model_path) {
                let archs: Vec<Option<&str>> = match self.selected_gpu_architecture(ctx) {
                    Some(a) => vec![Some(a)],
                    None => gpus.iter().map(|g| gpu_arch::architecture(&g.name)).collect(),
                };
                if gpu_arch::turbo4_auto_kv_allowed_all(&archs) {
                    set(&mut env, "XEON_AUTO_KV_TURBO4", "1".into());
                }
            }
            if self.dynamic_moe_lean_ram {
                set(&mut env, "XEON_AUTO_HOST_BANK", "lean".into());
            }
            set(&mut env, "XEON_AUTO_PLAN_FILE", self.plan_file(ctx).to_string_lossy().into_owned());
        } else if self.prefetch_experts && uses && ((self.ncmoe > 0 && !self.manual_full_gpu()) || self.router_mode) {
            let cliff = ctx.prefs.prefetch_cliff.get(&self.model_path).copied();
            if self.router_mode || cliff.is_none_or(|c| self.ncmoe < c) {
                set(&mut env, "GGML_SCHED_PREFETCH_EXPERTS", "1".into());
                set(&mut env, "GGML_CPU_NO_REPACK", "1".into());
            }
        }
        let (user_env, _) = self.extra_arg_tokens(ctx);
        if let Some(r) = self.repeatable_answers_env(ctx, &user_env) {
            set(&mut env, "XEON_DMOE_REPEATABLE", r);
        }
        env.extend(user_env);
        env
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CardFit {
    pub ctx: i64,
    pub devices: i64,
    pub per_card_mb: i64,
    pub kv: String,
}

/// The card the expert tier runs on when none is picked: the one with the most free VRAM.
pub fn expert_tier_card(cards: &[GpuStat]) -> Option<i64> {
    first_max_by(cards.iter(), |s| s.free_mb).map(|s| s.id)
}

/// The card a host-placed model names for the prompt offload, and why not.
pub fn prompt_offload_card(placement: ModelPlacement, is_moe: bool, gpus: &[GpuDevice], excluded: &BTreeSet<i64>) -> (Option<i64>, String) {
    if placement != ModelPlacement::Host {
        return (None, "not a host placement".into());
    }
    if is_moe {
        return (None, "MoE prompt offload not validated (ticket 12)".into());
    }
    match first_max_by(gpus.iter().filter(|g| !g.is_integrated && !excluded.contains(&g.index)), |g| g.index) {
        Some(c) => (Some(c.index), format!("card {}", c.index)),
        None => (None, "no healthy card".into()),
    }
}

fn fnv1a(s: &str) -> u64 {
    s.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtp_stems() {
        assert_eq!(mtp_stem("Qwen3.6-35B-A3B-UD-Q4_K_S.gguf"), "qwen3.6-35b-a3b");
        assert_eq!(mtp_stem("mtp-Qwen3.6-35B-A3B-Q8_0.gguf"), "qwen3.6-35b-a3b");
        assert_eq!(mtp_stem("Model.mtp.gguf"), "model");
        assert_eq!(mtp_stem("Big-00001-of-00003.gguf"), "big");
    }

    #[test]
    fn prompt_offload_takes_the_highest_healthy_card() {
        let gpus = vec![GpuDevice::new(0, "AMD FirePro D700", 6144), GpuDevice::new(1, "AMD FirePro D700", 6144)];
        assert_eq!(prompt_offload_card(ModelPlacement::Host, false, &gpus, &BTreeSet::new()).0, Some(1));
        assert_eq!(prompt_offload_card(ModelPlacement::Host, false, &gpus, &[1].into()).0, Some(0));
        assert_eq!(prompt_offload_card(ModelPlacement::Host, true, &gpus, &BTreeSet::new()).0, None);
    }

    #[test]
    fn expert_tier_keeps_the_first_card_on_a_tie() {
        let s = [GpuStat { id: 0, free_mb: 5000 }, GpuStat { id: 1, free_mb: 5000 }];
        assert_eq!(expert_tier_card(&s), Some(0));
    }
}
