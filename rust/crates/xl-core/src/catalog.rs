// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! The chat model catalog (`Catalog`): known models with measured specs, and the spec of a local file.

use crate::gguf;
use crate::hardware::ModelSpec;
use crate::model_name;
use std::path::Path;
use std::sync::LazyLock;

#[derive(Debug, Clone)]
pub struct CatalogModel {
    pub name: &'static str,
    pub detail: &'static str,
    pub url: &'static str,
    pub spec: ModelSpec,
    pub is_vision: bool,
}

impl CatalogModel {
    pub fn file_name(&self) -> &'static str {
        self.url.rsplit('/').next().unwrap_or(self.url)
    }
    pub fn is_coder(&self) -> bool {
        self.name.to_lowercase().contains("coder")
    }
}

fn spec(file_gb: f64, params_b: f64, layers: i64, active: Option<f64>) -> ModelSpec {
    let mut s = ModelSpec::new(file_gb, params_b, layers, active.is_some());
    s.active_params_b = active.unwrap_or(0.0);
    s
}


pub static MODELS: LazyLock<Vec<CatalogModel>> = LazyLock::new(|| {
    let m = |name, detail, url, spec, is_vision| CatalogModel { name, detail, url, spec, is_vision };
    vec![
        m("Qwen3-4B", "Blazing fast, great for simple tasks and drafts",
          "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf", spec(2.4, 4.0, 36, None), false),
        m("Gemma-3-4B Vision", "Official llama.cpp vision pair, compact and multilingual",
          "https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF/resolve/main/gemma-3-4b-it-Q4_K_M.gguf", spec(2.3, 4.0, 34, None), true),
        m("Qwen3-VL-2B Vision", "Tiny, fast vision model (ggml-org): captions and reads text in images. Can be unpredictable on long replies",
          "https://huggingface.co/ggml-org/Qwen3-VL-2B-Instruct-GGUF/resolve/main/Qwen3-VL-2B-Instruct-Q8_0.gguf", spec(1.83, 2.0, 28, None), true),
        m("Llama-3.1-8B", "Meta's classic: solid and widely compatible",
          "https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf", spec(4.9, 8.0, 32, None), false),
        m("Qwen3-8B", "Speed/quality balance, with thinking mode",
          "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf", spec(4.7, 8.2, 36, None), false),
        m("GLM-4-9B", "Zhipu's strong 9B: great quality for its size",
          "https://huggingface.co/unsloth/GLM-4-9B-0414-GGUF/resolve/main/GLM-4-9B-0414-Q4_K_M.gguf", spec(6.2, 9.4, 40, None), false),
        m("Gemma-4-12B", "Google's Gemma 4: multimodal, strong multilingual",
          "https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/main/gemma-4-12b-it-Q4_K_M.gguf", spec(7.1, 12.0, 48, None), true),
        m("Pixtral-12B Vision", "Mistral's vision model (ggml-org): strong image understanding and OCR",
          "https://huggingface.co/ggml-org/pixtral-12b-GGUF/resolve/main/pixtral-12b-Q4_K_M.gguf", spec(7.48, 12.0, 40, None), true),
        m("Qwen3-14B", "Large dense model; barely fits in 12 GB VRAM",
          "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/main/Qwen3-14B-Q4_K_M.gguf", spec(8.4, 14.8, 40, None), false),
        m("GPT-OSS-20B", "OpenAI's MoE (3.6B active), solid reasoning",
          "https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/resolve/main/gpt-oss-20b-MXFP4.gguf", spec(12.1, 20.9, 24, Some(3.6)), false),
        m("Gemma-4-26B-A4B", "Gemma 4 MoE (4B active): high quality in hybrid",
          "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf", spec(17.0, 26.0, 48, Some(4.0)), true),
        m("Qwen3-30B-A3B Instruct", "MoE (3B active): best quality for this machine",
          "https://huggingface.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/resolve/main/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", spec(17.3, 30.5, 48, Some(3.0)), false),
        m("Qwen3.6-35B-A3B", "Qwen's newest MoE generation — frontier-class local quality",
          "https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf", spec(19.5, 35.4, 40, Some(3.0)), false),
        m("Qwen3-Coder-30B-A3B", "MoE specialized in coding and agentic tasks",
          "https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/main/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf", spec(17.3, 30.5, 48, Some(3.0)), false),
    ]
});

/// Spec for a model file on disk: the catalog's numbers when the file name matches, else an estimate.
pub fn spec_for_path(path: &str, file_bytes: i64, is_moe: bool) -> ModelSpec {
    let p = Path::new(path);
    let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let kv = ModelSpec::kv_bytes_per_token_at(p);
    let split = if path.is_empty() { None } else { gguf::weight_split(p) };
    if let Some(m) = MODELS.iter().find(|m| m.file_name() == name) {
        let mut s = m.spec.clone();
        s.kv_bytes_per_token = kv;
        s.apply(split);
        return s;
    }
    let active = if is_moe { model_name::active_params_b(name) } else { None };
    ModelSpec::estimated(file_bytes, is_moe, active, kv, split)
}
