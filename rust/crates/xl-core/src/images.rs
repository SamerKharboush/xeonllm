// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! Image generation: the model catalog, the VRAM and command-buffer limits, output framing, and the rules
//! for running on a card without unified memory (tickets 38, 39) or on a display card (v0.3 ticket 27).
//! Port of `Sources/Images/ImageGen.swift` and `ImageGPUGuard.swift` (0.2.12). The catalog is the 0.2.12
//! catalog as recorded by the Swift app (`data/image-catalog.json`); golden cases in `tests/golden/image-rules.jsonl`.

use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::LazyLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ComponentKind {
    Checkpoint,
    Diffusion,
    Vae,
    AudioVAE,
    Connectors,
    TextEncoder,
    LlmVision,
    T5,
    ClipL,
}

/// One downloadable piece of an image model, tagged with the sd-cli flag it maps to.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageGenComponent {
    pub kind: ComponentKind,
    pub url_string: String,
    pub file_name: String,
    #[serde(rename = "sizeGB")]
    pub size_gb: f64,
    /// Names the catalog downloaded this file under before; a copy already on disk still counts.
    #[serde(default)]
    pub former_file_names: Vec<String>,
}

impl ImageGenComponent {
    pub fn flag(&self) -> &'static str {
        match self.kind {
            ComponentKind::Checkpoint => "--model",
            ComponentKind::Diffusion => "--diffusion-model",
            ComponentKind::Vae => "--vae",
            ComponentKind::AudioVAE => "--audio-vae",
            ComponentKind::Connectors => "--embeddings-connectors",
            ComponentKind::TextEncoder => "--llm",
            ComponentKind::LlmVision => "--llm_vision",
            ComponentKind::T5 => "--t5xxl",
            ComponentKind::ClipL => "--clip_l",
        }
    }

    pub fn label(&self) -> &'static str {
        match self.kind {
            ComponentKind::Checkpoint => "Model",
            ComponentKind::Diffusion => "Diffusion model",
            ComponentKind::Vae => "VAE",
            ComponentKind::AudioVAE => "Audio VAE",
            ComponentKind::Connectors => "Connectors",
            ComponentKind::LlmVision => "Vision projector",
            ComponentKind::TextEncoder | ComponentKind::T5 | ComponentKind::ClipL => "Text encoder",
        }
    }
}

/// An image-generation model the app can install and run.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageGenModel {
    pub name: String,
    pub detail: String,
    pub components: Vec<ImageGenComponent>,
    pub default_steps: i64,
    pub cfg_scale: f64,
    #[serde(rename = "minVRAMGB")]
    pub min_vram_gb: f64,
    pub recommendable: bool,
    pub max_long_edge: i64,
    /// Lower ceiling on a card that also draws the desktop; 0 = same as `max_long_edge`.
    pub display_max_long_edge: i64,
    pub native_long_edge: i64,
    pub trained_square_only: bool,
    /// Extra VRAM (GB) per pixel² for attention built whole; 0 when the attention is streamed.
    #[serde(rename = "attnVRAMSq")]
    pub attn_vram_sq: f64,
    pub half_partials: bool,
    pub max_reference_images: i64,
    pub reference_resolution: i64,
    pub extra_args: Vec<String>,
    #[serde(rename = "largeVAETile")]
    pub large_vae_tile: Option<i64>,
    pub sigmas: Vec<f64>,
}

impl ImageGenModel {
    pub fn max_long_edge(&self, drives_display: bool) -> i64 {
        if drives_display && self.display_max_long_edge > 0 {
            self.max_long_edge.min(self.display_max_long_edge)
        } else {
            self.max_long_edge
        }
    }

    /// Metal reports the working-set limit, not physical VRAM, so the class check tolerates a small shortfall.
    pub fn fits_vram_class(&self, vram_gb: f64) -> bool {
        vram_gb >= self.min_vram_gb * 0.9
    }

    pub fn fits_gpu(&self, main_vram: f64, aux_vram: Option<f64>) -> bool {
        match aux_vram {
            None => self.fits_vram_class(main_vram),
            Some(aux) => {
                self.aux_holds(Some(aux))
                    && !limits::base_sizes(main_vram, self.resident_gb(), self.attn_vram_sq, self.max_long_edge, true).is_empty()
            }
        }
    }

    pub fn aux_holds(&self, aux_vram: Option<f64>) -> bool {
        aux_vram.map_or(true, |aux| aux >= self.total_gb() - self.resident_gb())
    }

    pub fn is_transformer(&self) -> bool {
        self.components.iter().any(|c| c.kind == ComponentKind::Diffusion)
    }

    /// Steps a run takes: a fixed schedule wins over the requested count.
    pub fn steps(&self, requested: i64) -> i64 {
        if self.sigmas.is_empty() { requested } else { self.sigmas.len() as i64 - 1 }
    }

    pub fn total_gb(&self) -> f64 {
        self.components.iter().map(|c| c.size_gb).sum()
    }

    /// What stays in VRAM while sampling: the checkpoint or diffusion transformer.
    pub fn resident_gb(&self) -> f64 {
        self.components
            .iter()
            .filter(|c| matches!(c.kind, ComponentKind::Checkpoint | ComponentKind::Diffusion))
            .map(|c| c.size_gb)
            .fold(None, |m: Option<f64>, s| Some(m.map_or(s, |m| m.max(s))))
            .unwrap_or_else(|| self.total_gb())
    }
}

pub mod catalog {
    use super::*;

    static MODELS: LazyLock<Vec<ImageGenModel>> = LazyLock::new(|| {
        serde_json::from_str(include_str!("../data/image-catalog.json")).expect("image catalog is valid")
    });

    pub const SD15: &str = "SD 1.5";
    pub const Z_IMAGE_TURBO: &str = "Z-Image Turbo";
    /// Sentinel id for the user's own model.
    pub const CUSTOM_ID: &str = "__custom__";

    /// Curated order, small to large; within a VRAM tie the earlier one is the recommendation.
    pub fn models() -> &'static [ImageGenModel] {
        &MODELS
    }

    pub fn model(id: &str) -> Option<&'static ImageGenModel> {
        models().iter().find(|m| m.name == id)
    }

    /// The highest min-VRAM tier that fits, and within a tie the earliest listed.
    pub fn recommended(vram_gb: f64) -> Option<&'static ImageGenModel> {
        let fitting: Vec<_> = models().iter().filter(|m| m.recommendable && m.fits_vram_class(vram_gb)).collect();
        let top = fitting.iter().map(|m| m.min_vram_gb).fold(None, |a: Option<f64>, v| Some(a.map_or(v, |a| a.max(v))))?;
        fitting.into_iter().find(|m| m.min_vram_gb == top)
    }

    /// A model from user-picked files, assumed to be the SD/SDXL UNet family for the VRAM cap.
    pub fn custom(model: (&str, f64), vae: Option<(&str, f64)>, text_encoder: Option<(&str, f64)>, is_diffusion: bool, steps: i64, cfg: f64) -> ImageGenModel {
        let comp = |kind, (path, gb): (&str, f64)| ImageGenComponent {
            kind,
            url_string: String::new(),
            file_name: path.to_owned(),
            size_gb: gb,
            former_file_names: vec![],
        };
        let mut components = vec![comp(if is_diffusion { ComponentKind::Diffusion } else { ComponentKind::Checkpoint }, model)];
        components.extend(vae.filter(|(p, _)| !p.is_empty()).map(|v| comp(ComponentKind::Vae, v)));
        components.extend(text_encoder.filter(|(p, _)| !p.is_empty()).map(|t| comp(ComponentKind::TextEncoder, t)));
        ImageGenModel {
            name: "Custom".into(),
            detail: "Your own model. Set steps and CFG to match its card.".into(),
            components,
            default_steps: steps,
            cfg_scale: cfg,
            min_vram_gb: 0.0,
            recommendable: true,
            max_long_edge: 2048,
            display_max_long_edge: 0,
            native_long_edge: 0,
            trained_square_only: false,
            attn_vram_sq: 3.4e-12,
            half_partials: false,
            max_reference_images: 0,
            reference_resolution: 1024,
            extra_args: vec![],
            large_vae_tile: None,
            sigmas: vec![],
        }
    }
}

/// Resolution and command-buffer limits derived from the GPU.
pub mod limits {
    /// Estimated peak VRAM (GB): resident weights, runtime, and the larger of the diffusion and VAE graphs.
    pub fn est_vram_gb(px: i64, resident_gb: f64, attn_vram_sq: f64, streamed_attention: bool) -> f64 {
        let p = px as f64;
        if !streamed_attention {
            return resident_gb + 1.0 + 4.5e-6 * p + attn_vram_sq * p * p;
        }
        let graph_mb = (6.6e-4 * p).max(500.0);
        resident_gb + 0.5 + graph_mb / 1024.0
    }

    /// Whether this GPU runs attention through the card's own kernels (linear graph); 64-wide GCN cards lose it in safe mode.
    pub fn streams_attention(gpu_architecture: &str, extra_args: &str) -> bool {
        !extra_args.contains("GGML_METAL_WAVE64_SAFEMODE") || gpu_architecture != "GCN / Vega"
    }

    /// Long-edge sizes to offer: a 16:9 frame at that base must fit, capped by the model's quality ceiling.
    pub fn base_sizes(vram_gb: f64, resident_gb: f64, attn_vram_sq: f64, max_long_edge: i64, streamed_attention: bool) -> Vec<i64> {
        const CANDIDATES: [i64; 15] = [512, 640, 768, 896, 1024, 1152, 1280, 1440, 1600, 1792, 1920, 2048, 2304, 2560, 3072];
        CANDIDATES
            .into_iter()
            .filter(|&base| {
                if base > max_long_edge {
                    return false;
                }
                let short = 256.max(((base as f64) * 9.0 / 16.0 / 64.0).round() as i64 * 64);
                fits(base, short, vram_gb, resident_gb, attn_vram_sq, streamed_attention)
            })
            .collect()
    }

    pub fn fits(width: i64, height: i64, vram_gb: f64, resident_gb: f64, attn_vram_sq: f64, streamed_attention: bool) -> bool {
        est_vram_gb(width * height, resident_gb, attn_vram_sq, streamed_attention) <= vram_gb
    }

    pub fn vram_fraction(width: i64, height: i64, vram_gb: f64, resident_gb: f64, attn_vram_sq: f64, streamed_attention: bool) -> f64 {
        est_vram_gb(width * height, resident_gb, attn_vram_sq, streamed_attention) / vram_gb.max(0.1)
    }

    /// Pixels each reference image is scaled to: full size for one or two, then a share of two full-size ones.
    pub fn reference_pixels(count: i64, resolution: i64) -> Option<i64> {
        if count <= 0 || resolution <= 0 {
            return None;
        }
        let full = resolution * resolution;
        Some(if count <= 2 { full } else { (256 * 256).max(2 * full / count) })
    }

    /// Command buffers per diffusion step; 8 is the engine's maximum.
    pub fn n_cb(width: i64, height: i64) -> i64 {
        let px = (width * height) as f64;
        8.min(1.max((px / 450_000.0).ceil() as i64))
    }
}

/// Output framing; the base is the long edge, snapped to the 64 px latent grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageAspect {
    Square,
    Landscape,
    Portrait,
    Photo,
    PhotoTall,
    Cinema,
    Custom,
}

impl ImageAspect {
    pub const ALL: [ImageAspect; 7] = [Self::Square, Self::Landscape, Self::Portrait, Self::Photo, Self::PhotoTall, Self::Cinema, Self::Custom];

    pub fn raw(self) -> &'static str {
        match self {
            Self::Square => "1:1",
            Self::Landscape => "16:9",
            Self::Portrait => "9:16",
            Self::Photo => "4:3",
            Self::PhotoTall => "3:4",
            Self::Cinema => "2.39:1",
            Self::Custom => "custom",
        }
    }

    pub fn from_raw(raw: &str) -> Option<ImageAspect> {
        Self::ALL.into_iter().find(|a| a.raw() == raw)
    }

    pub fn grid_snap(v: f64) -> i64 {
        256.max((v / 64.0).round() as i64 * 64)
    }

    pub fn dimensions(self, base: i64) -> (i64, i64) {
        let short9x16 = Self::grid_snap(base as f64 * 9.0 / 16.0);
        let short3x4 = Self::grid_snap(base as f64 * 3.0 / 4.0);
        match self {
            Self::Square | Self::Custom => (base, base),
            Self::Landscape => (base, short9x16),
            Self::Portrait => (short9x16, base),
            Self::Photo => (base, short3x4),
            Self::PhotoTall => (short3x4, base),
            Self::Cinema => (base, Self::grid_snap(base as f64 / 2.39)),
        }
    }

    /// A free "W:H" ratio with `base` as the long edge; square when unparseable.
    pub fn custom_dimensions(ratio: &str, base: i64) -> (i64, i64) {
        let parts: Vec<f64> = ratio.split([':', 'x', '/', ' ']).filter(|s| !s.is_empty()).filter_map(crate::subtitles::swift_double).collect();
        if parts.len() != 2 || parts[0] <= 0.0 || parts[1] <= 0.0 {
            return (base, base);
        }
        let (rw, rh) = (parts[0], parts[1]);
        if rw >= rh {
            (base, Self::grid_snap(base as f64 * rh / rw))
        } else {
            (Self::grid_snap(base as f64 * rw / rh), base)
        }
    }
}

/// Step caching in the sampler (cache-dit, spectrum, easycache).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFastMode {
    Off,
    CacheDit,
    Spectrum,
    Easycache,
}

impl ImageFastMode {
    pub fn raw(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::CacheDit => "cache-dit",
            Self::Spectrum => "spectrum",
            Self::Easycache => "easycache",
        }
    }

    pub fn supports(self, model: &ImageGenModel) -> bool {
        if !model.sigmas.is_empty() {
            return self == Self::Off;
        }
        match self {
            Self::Off | Self::Spectrum => true,
            Self::CacheDit | Self::Easycache => model.is_transformer(),
        }
    }

    pub fn args(self, model: &ImageGenModel) -> Vec<String> {
        if self == Self::Off || !self.supports(model) {
            vec![]
        } else {
            vec!["--cache-mode".into(), self.raw().into()]
        }
    }
}

/// sd-cli `--backend` for the encoder/VAE split: diffusion on Metal slot 0, text encoder and VAE on slot 1.
/// Entries from the model's own spec win per module (keys normalised, since sd-cli takes synonyms).
pub fn split_backend_spec(overrides: Option<&str>) -> String {
    fn canon(key: &str) -> &str {
        match key {
            "model" | "unet" | "dit" => "diffusion",
            "clip" | "text" | "textencoder" | "textencoders" | "conditioner" | "cond" | "llm" | "t5" | "t5xxl" => "te",
            "firststage" | "autoencoder" | "tae" => "vae",
            other => other,
        }
    }
    let mut map: BTreeMap<String, String> =
        [("diffusion", "mtl0"), ("te", "mtl1"), ("vae", "mtl1")].into_iter().map(|(k, v)| (k.into(), v.into())).collect();
    for pair in overrides.unwrap_or("").split(',').filter(|s| !s.is_empty()) {
        let kv: Vec<String> = pair.splitn(2, '=').map(|s| s.trim().to_lowercase()).collect();
        if kv.len() == 2 && !kv[0].is_empty() && !kv[1].is_empty() {
            map.insert(canon(&kv[0]).to_owned(), kv[1].clone());
        }
    }
    map.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(",")
}

/// Only configurations measured safe on a card without unified memory run there (tickets 38, 39).
pub mod guard {
    use super::catalog::{SD15, Z_IMAGE_TURBO};
    use std::collections::BTreeMap;

    pub const CODE: &str = "UNMEASURED_ON_GPU";
    pub const MESSAGE: &str = "Not available on this GPU yet: only SD 1.5 and Z-Image Turbo at 512x512 or smaller have been measured safe on a card without unified memory. Other models, larger sizes, video and upscaling can run one GPU job long enough to restart the Mac, so they stay off until they are measured.";

    /// Largest edge measured per model on a FirePro D700 (method in ImageGPUGuard.swift, 0.2.12).
    pub fn measured_edge(model_name: &str) -> Option<i64> {
        match model_name {
            SD15 | Z_IMAGE_TURBO => Some(512),
            _ => None,
        }
    }

    pub fn is_measured_model(model_name: &str) -> bool {
        measured_edge(model_name).is_some()
    }

    pub fn allows_image(model_name: &str, width: i64, height: i64, discrete: bool) -> bool {
        if !discrete {
            return true;
        }
        measured_edge(model_name).is_some_and(|edge| width <= edge && height <= edge)
    }

    /// Video (Wan) and the ESRGAN upscaler are not measured on a discrete card.
    pub fn allows_video(discrete: bool) -> bool {
        !discrete
    }

    pub fn allows_upscale(discrete: bool) -> bool {
        !discrete
    }

    /// Splits that keep every command buffer short (image/0069): slices of attention, convolution and linear layers.
    pub fn split_environment(model_name: &str) -> BTreeMap<String, String> {
        let mut env: BTreeMap<String, String> = [
            ("XEON_SD_FA_QCHUNK", "1024"),
            ("XEON_SD_CONV_MAX_GMAC", "4"),
            ("XEON_SD_LINEAR_MAX_GMAC", "4"),
            ("XEON_MTL_MAX_NODES_PER_CB", "4"),
        ]
        .into_iter()
        .map(|(k, v)| (k.into(), v.into()))
        .collect();
        if model_name == Z_IMAGE_TURBO {
            env.insert("XEON_SD_FA_MAX_GMAC".into(), "0.25".into());
        }
        env
    }

    /// Adds the model's split environment when any picked card has no unified memory; a value the user set wins.
    pub fn apply_splits(env: &mut BTreeMap<String, String>, any_discrete: bool, model_name: &str) {
        if !any_discrete {
            return;
        }
        for (k, v) in split_environment(model_name) {
            env.entry(k).or_insert(v);
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Card {
        pub discrete: bool,
        pub headless: bool,
    }

    /// Z-Image on a display card moves its encoder and VAE to a headless card when one exists and none was
    /// chosen (v0.3 ticket 27). Returns the diffusion and encoder/VAE indices; -1 keeps a slot as it was.
    pub fn placement(model_name: &str, gpu_index: i64, aux_gpu_index: i64, cards: &[Card], default_index: Option<usize>) -> (i64, i64) {
        let unchanged = (gpu_index, aux_gpu_index);
        if model_name != Z_IMAGE_TURBO || aux_gpu_index >= 0 {
            return unchanged;
        }
        let gpu = if gpu_index >= 0 { Some(gpu_index as usize) } else { default_index };
        let Some(gpu) = gpu.filter(|&g| g < cards.len() && cards[g].discrete && !cards[g].headless) else {
            return unchanged;
        };
        match (0..cards.len()).find(|&i| i != gpu && cards[i].discrete && cards[i].headless) {
            Some(aux) => (gpu as i64, aux as i64),
            None => unchanged,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::guard::{placement, Card};
    use super::*;

    #[test]
    fn catalog_loads_in_curated_order() {
        let names: Vec<_> = catalog::models().iter().map(|m| m.name.as_str()).collect();
        assert_eq!(&names[..3], &["SD 1.5", "Z-Image Turbo", "SDXL Turbo"]);
        assert_eq!(names.len(), 16);
    }

    #[test]
    fn z_image_leaves_the_display_card() {
        let (d, h) = (Card { discrete: true, headless: false }, Card { discrete: true, headless: true });
        assert_eq!(placement(catalog::Z_IMAGE_TURBO, -1, -1, &[d, h], Some(0)), (0, 1));
        assert_eq!(placement(catalog::Z_IMAGE_TURBO, 1, -1, &[d, h], Some(0)), (1, -1));
        assert_eq!(placement(catalog::SD15, 0, -1, &[d, h], Some(0)), (0, -1));
    }

    #[test]
    fn framing() {
        assert_eq!(ImageAspect::Landscape.dimensions(1024), (1024, 576));
        assert_eq!(ImageAspect::custom_dimensions("21:9", 1024), (1024, 448));
        assert_eq!(limits::n_cb(1024, 1024), 3);
    }
}
