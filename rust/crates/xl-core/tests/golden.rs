// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! Parity gate: replays the cases the 0.2.x Swift app recorded (`XEON_RECORD_DIR=… swift test --filter
//! BehaviourRecorderTests`) and requires the Rust port to give the same output for every one.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use xl_core::settings::{self, Store, Value as SValue};
use xl_core::hardware::{self, estimator, GpuDevice, HardwareInfo, MemoryEstimate, ModelSpec};
use xl_core::bench::{self, BenchResult};
use xl_core::{gguf, images, launch, model_name, subtitles};

struct Case {
    line: usize,
    func: String,
    input: Value,
    output: Value,
}

fn load(family: &str) -> Vec<Case> {
    let path = format!("{}/tests/golden/{family}.jsonl", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| {
            let v: Value = serde_json::from_str(l).unwrap_or_else(|e| panic!("{path}:{}: {e}", i + 1));
            Case { line: i + 1, func: v["fn"].as_str().unwrap().to_owned(), input: v["input"].clone(), output: v["output"].clone() }
        })
        .collect()
}

/// JSON equality where 1 and 1.0 are the same number, as they are to the Swift encoder.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same(p, q)),
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w)))
        }
        _ => a == b,
    }
}

/// Runs every case of a family through `run`; a function the port does not cover yet fails the test.
fn replay(family: &str, run: impl Fn(&str, &Value) -> Option<Value>) {
    replay_only(family, |_| true, run)
}

/// Replays the cases whose function `keep` accepts; a family ported in steps names the functions done so far.
fn replay_only(family: &str, keep: impl Fn(&str) -> bool, run: impl Fn(&str, &Value) -> Option<Value>) {
    let cases: Vec<_> = load(family).into_iter().filter(|c| keep(&c.func)).collect();
    assert!(!cases.is_empty(), "{family}: no cases");
    let mut per_fn: BTreeMap<String, usize> = BTreeMap::new();
    let mut failures = Vec::new();
    for c in &cases {
        match run(&c.func, &c.input) {
            None => failures.push(format!("line {}: {} is not ported", c.line, c.func)),
            Some(got) if !same(&got, &c.output) => failures.push(format!(
                "line {}: {}({})\n  want {}\n  got  {}",
                c.line, c.func, c.input, c.output, got
            )),
            Some(_) => *per_fn.entry(c.func.clone()).or_default() += 1,
        }
    }
    assert!(failures.is_empty(), "{family}: {} of {} cases differ\n{}", failures.len(), cases.len(), failures.join("\n"));
    eprintln!("{family}: {} cases pass {per_fn:?}", cases.len());
}

#[test]
fn subtitles_match_the_swift_app() {
    replay("subtitles", |func, input| {
        let cues = || subtitles::parse_srt(input.as_str().unwrap());
        Some(match func {
            "SubtitleCue.parseSRT" => serde_json::to_value(cues()).unwrap(),
            "SubtitleCue.srt" => json!(subtitles::srt(&cues())),
            "SubtitleCue.vtt" => json!(subtitles::vtt(&cues())),
            "SubtitleCue.plainText" => json!(subtitles::plain_text(&cues())),
            "SubtitleCue.timestamp" => {
                json!(subtitles::timestamp(input["seconds"].as_f64().unwrap(), input["decimal"].as_str().unwrap()))
            }
            _ => return None,
        })
    });
}

#[test]
fn model_names_match_the_swift_app() {
    replay("model-names", |func, input| {
        let s = input.as_str().unwrap();
        Some(match func {
            "ModelName.family(forText:)" => json!(model_name::family_for_text(s)),
            "ModelName.activeParamsB" => json!(model_name::active_params_b(s)),
            "ModelName.looksMoE" => json!(model_name::looks_moe(s)),
            "ModelName.parseHuggingFaceURL" => match model_name::parse_hugging_face_url(s, None) {
                Some(r) => json!({"author": r.author, "repo": r.repo, "rawRepo": r.raw_repo}),
                None => Value::Null,
            },
            _ => return None,
        })
    });
}

#[test]
fn model_titles_match_the_swift_app() {
    replay("model-titles", |func, input| {
        if func != "ModelName.init" {
            return None;
        }
        let m = model_name::ModelName::new(input.as_str().unwrap());
        Some(json!({
            "title": m.title, "quant": m.quant, "badges": m.badges, "display": m.display(),
            "paramsB": m.params_b(), "family": m.family(),
        }))
    });
}

/// Rebuilds the store the recorder filled: the first 24 resettable keys in sorted order, a Bool, Int, String
/// and Double in turn, plus a key that is not a setting.
fn recorder_store(keys: &[String]) -> Store {
    let mut d = Store::new();
    for (i, k) in keys.iter().enumerate() {
        let v = match i % 4 {
            0 => SValue::Bool(i % 3 == 0),
            1 => SValue::Int(i as i64 * 7),
            2 => SValue::String(format!("value-{i}")),
            _ => SValue::Double(i as f64 / 4.0),
        };
        d.set(k, v);
    }
    d.set("dev.xeonllm.recorder.unknown", SValue::String("not exported".into()));
    d
}

#[test]
fn settings_archive_matches_the_swift_app() {
    let cases = load("settings-archive");
    let keys: Vec<String> =
        serde_json::from_value(cases.iter().find(|c| c.func == "SettingsArchive.exportData").unwrap().input["keys"].clone()).unwrap();
    let store = recorder_store(&keys);
    replay("settings-archive", |func, input| {
        Some(match (func, input.as_str()) {
            ("SettingsArchive.exportData", _) => settings::export_json(&store, "$TIME"),
            ("SettingsArchive.importData", None) => {
                let mut back = Store::new();
                let n = settings::import_data(&settings::export_data(&store, "t"), &mut back).unwrap();
                let values: serde_json::Map<String, Value> =
                    keys.iter().filter_map(|k| back.get(k).map(|v| (k.clone(), json!(v.describe())))).collect();
                json!({"count": n, "values": values})
            }
            ("SettingsArchive.importData", Some(bad)) => match settings::import_data(bad.as_bytes(), &mut Store::new()) {
                Ok(n) => json!({"count": n}),
                Err(e) => json!({
                    "error": if e == settings::ArchiveError::Unreadable { "NSError" } else { "SettingsArchiveError" },
                    "message": e.message(),
                }),
            },
            _ => return None,
        })
    });
}

#[test]
fn image_rules_match_the_swift_app() {
    replay("image-rules", |func, input| {
        let model = || images::catalog::model(input["model"].as_str().or(input.as_str()).unwrap()).expect("catalog model");
        Some(match func {
            "ImageGenerator.splitBackendSpec" => json!(images::split_backend_spec(input.as_str())),
            "ImageGPUGuard.allowsImage" => json!(images::guard::allows_image(
                input["model"].as_str().unwrap(),
                input["w"].as_i64().unwrap(),
                input["h"].as_i64().unwrap(),
                input["discrete"].as_bool().unwrap()
            )),
            "ImageGenModel.steps" => json!(model().steps(input["requested"].as_i64().unwrap())),
            "ImageGenModel.residentGB" => json!(model().resident_gb()),
            _ => return None,
        })
    });
}

/// The launch helpers that need no hardware; `arguments` and `environment` replay once the settings model is ported.
#[test]
fn launch_helpers_match_the_swift_app() {
    use xl_core::server::{FixedKey, LaunchContext, ModelPrefs, NoTools, ServerSettings};
    // The recorder's two fixture models, byte for byte (`BehaviourRecorderTests.gguf`).
    let dir = std::env::temp_dir().join(format!("xl-core-launch-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let fixture = |name: &str, values: &[(&str, u32)]| {
        let mut d = b"GGUF".to_vec();
        d.extend(3u32.to_le_bytes());
        d.extend(0u64.to_le_bytes());
        d.extend((values.len() as u64).to_le_bytes());
        for (k, v) in values {
            d.extend((k.len() as u64).to_le_bytes());
            d.extend(k.as_bytes());
            d.extend(4u32.to_le_bytes());
            d.extend(v.to_le_bytes());
        }
        std::fs::write(dir.join(name), d).unwrap();
    };
    fixture("Dense-8B-Q4_K_M.gguf", &[("llama.block_count", 36), ("llama.attention.head_count", 32)]);
    fixture("Moe-35B-A3B-Q6_K.gguf", &[("qwen35moe.block_count", 40), ("qwen35moe.expert_count", 256), ("qwen35moe.expert_used_count", 8)]);
    let fixtures = dir.to_string_lossy().into_owned();
    // The machine the cases were recorded on: a Mac Pro 6,1 with two FirePro D700, no card excluded, and none of
    // the per-model choices set (the test host's defaults domain is empty).
    let inherited: BTreeMap<String, String> = [("HOME", "/Users/test"), ("PATH", "/usr/bin:/bin")].iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    let ctx = LaunchContext {
        hardware: HardwareInfo {
            cpu_brand: "Intel(R) Xeon(R) CPU E5-2697 v2 @ 2.70GHz".into(),
            physical_cores: 12,
            logical_cores: 24,
            ram_gb: 64.0,
            arch: "x86_64".into(),
            model: "Mac Pro (MacPro6,1)".into(),
            os_version: "macOS 15.7".into(),
            gpus: vec![GpuDevice::new(0, "AMD FirePro D700", 6144), GpuDevice::new(1, "AMD FirePro D700", 6144)],
        },
        excluded_cards: Default::default(),
        vram: vec![],
        peer_bridge_override: Some(false),
        apple_silicon: false,
        app_version: "0.2.12".into(),
        inherited_env: inherited.clone(),
        merged_path: "/merged/path".into(),
        chat_ui_args: vec![],
        prefs: ModelPrefs::default(),
        keychain: Box::new(FixedKey("k".into())),
        tools: Box::new(NoTools),
        app_support: dir.join("support"),
    };
    let settings = |input: &Value| ServerSettings {
        server_binary: "/usr/bin/true".into(),
        model_path: input["model"].as_str().unwrap().replace("$FIXTURES", &fixtures),
        port: 18099,
        ngl: input["ngl"].as_i64().unwrap(),
        ncmoe: input["ncmoe"].as_i64().unwrap(),
        ctx: input["ctx"].as_i64().unwrap(),
        threads: 6,
        flash_attn: input["flashAttn"].as_str().unwrap().into(),
        no_mmap: input["noMmap"].as_bool().unwrap(),
        jinja: true,
        vram_reserve_mb: 1024,
        gpu_index: -1,
        extra_args: input["extraArgs"].as_str().unwrap().into(),
        cache_type_k: input["cacheTypeK"].as_str().unwrap().into(),
        cache_type_v: input["cacheTypeV"].as_str().unwrap().into(),
        mlock: input["mlock"].as_bool().unwrap(),
        ..Default::default()
    };
    let unfix = |s: &str| s.replace(&fixtures, "$FIXTURES");
    replay("engine-launch", |func, input| {
        Some(match func {
            "ServerSettings.loadMode" => json!(launch::load_mode(input["noMmap"].as_bool().unwrap(), input["mlock"].as_bool().unwrap())),
            "ServerSettings.gpuList(fromCSV:)" => json!(launch::gpu_list(input.as_str())),
            "ServerSettings.contextLabel" => json!(launch::context_label(input.as_i64().unwrap())),
            "ServerSettings.arguments" => json!(settings(input).arguments(&ctx).iter().map(|a| unfix(a)).collect::<Vec<_>>()),
            "ServerSettings.environment" => {
                // the recorder keeps only what the app adds or changes, PATH as a placeholder
                let env = settings(input).environment(&ctx);
                let mut out = serde_json::Map::new();
                for (k, v) in &env {
                    if inherited.get(k) != Some(v) {
                        out.insert(k.clone(), if k == "PATH" { json!("$MERGED_USER_SHELL_PATH") } else { json!(unfix(v)) });
                    }
                }
                for k in inherited.keys().filter(|k| !env.contains_key(*k)) {
                    out.insert(k.clone(), Value::Null);
                }
                Value::Object(out)
            }
            _ => return None,
        })
    });
}

/// Each case's header bytes are in its input; the path-based readers run on a copy written to a temporary file.
#[test]
fn gguf_headers_match_the_swift_app() {
    let dir = std::env::temp_dir().join(format!("xl-core-gguf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    replay("gguf-headers", |func, input| {
        let bytes = settings::base64_decode(input["base64"].as_str().unwrap()).unwrap();
        let path = dir.join(format!("{}.gguf", input["name"].as_str().unwrap()));
        std::fs::write(&path, &bytes).unwrap();
        Some(match func {
            "GGUFMetadataCache.parse" => match gguf::parse(&bytes) {
                None => Value::Null,
                Some(m) => {
                    let keys = ["general.architecture", "general.name", "general.url", "general.repo_url", "general.quantized_by",
                        "tokenizer.ggml.model", "general.source.url"];
                    let suffixes = ["block_count", "context_length", "expert_count", "expert_used_count", "attention.head_count",
                        "attention.head_count_kv", "neg.i8", "pos.i8", "neg.i16", "neg.i32", "pos.i64", "neg.i64",
                        "flag", "general.alignment", "wide", "long", "qwen35moe.context_length"];
                    let strings: serde_json::Map<_, _> = keys.iter().filter_map(|k| m.string(k).map(|v| (k.to_string(), json!(v)))).collect();
                    let u32s: serde_json::Map<_, _> = suffixes.iter().filter_map(|k| m.uint32(k).map(|v| (k.to_string(), json!(v)))).collect();
                    let maxes: serde_json::Map<_, _> = suffixes.iter().filter_map(|k| m.uint32_max(k).map(|v| (k.to_string(), json!(v)))).collect();
                    json!({"strings": strings, "uint32": u32s, "uint32Max": maxes, "tensorCount": m.tensor_count(),
                        "holdsWholeLayers": m.holds_whole_layers(), "fileTypeLabel": m.file_type_label(),
                        "trainedContext": m.trained_context(), "isMoE": m.is_moe()})
                }
            },
            "GGUFMetadataCache.weightSplit" => match gguf::weight_split_from(&bytes, input["fileSize"].as_u64().unwrap()) {
                None => Value::Null,
                Some(s) => json!({"expertBytes": s.expert_bytes, "lazyBytes": s.lazy_bytes}),
            },
            "GGUFMetadataCache.tensorFlags" => {
                let f = gguf::tensor_flags(&path);
                json!({"hasNextNTensor": f.has_next_n_tensor, "hasTurboQuantTensor": f.has_turbo_quant_tensor,
                    "hasBF16Tensor": f.has_bf16_tensor, "hasExpertScaleTensor": f.has_expert_scale_tensor,
                    "expertBytesPerLayer": f.expert_bytes_per_layer, "otherBytesPerLayer": f.other_bytes_per_layer})
            }
            "GGUFMetadataCache.hasNextNTensor" => json!(gguf::has_next_n_tensor(&path)),
            _ => return None,
        })
    });
    let _ = std::fs::remove_dir_all(&dir);
}

fn estimate_json(e: &MemoryEstimate) -> Value {
    json!({"vramGB": e.vram_gb, "ramGB": e.ram_gb, "suggestedNcmoe": e.suggested_ncmoe, "level": e.level as i64,
        "expectedSpeed": e.expected_speed, "placement": e.placement.raw()})
}

/// The machines and model specs are the recorder's own, read from the recording.
#[test]
fn hardware_estimates_match_the_swift_app() {
    let cases = load("hardware-estimates");
    let output = |f: &str| cases.iter().find(|c| c.func == f).unwrap().output.as_array().unwrap().clone();
    let machines: BTreeMap<String, HardwareInfo> =
        output("recorder.machines").into_iter().map(|m| (m["name"].as_str().unwrap().to_owned(), serde_json::from_value(m["hw"].clone()).unwrap())).collect();
    let specs: BTreeMap<String, ModelSpec> =
        output("recorder.specs").into_iter().map(|m| (m["name"].as_str().unwrap().to_owned(), serde_json::from_value(m["spec"].clone()).unwrap())).collect();
    let gpu = |name: &str| GpuDevice::new(0, name, 8192);
    replay("hardware-estimates", |func, input| {
        let hw = || &machines[input["machine"].as_str().or(input.as_str()).unwrap()];
        let spec = || &specs[input["spec"].as_str().or(input.as_str()).unwrap()];
        let i = |k: &str| input[k].as_i64().unwrap();
        let f = |k: &str| input[k].as_f64().unwrap();
        Some(match func {
            "recorder.machines" | "recorder.specs" => cases.iter().find(|c| c.func == func).unwrap().output.clone(),
            "HardwareInfo.summary" => {
                let hw = hw();
                let eligible = hw.split_eligible_gpus();
                json!({
                    "cpuShortName": hw.cpu_short_name(), "vramGB": hw.vram_gb(), "combinedVramGB": hw.combined_vram_gb(),
                    "bestGPU": hw.best_gpu().map(|g| g.index), "splitEligible": eligible.iter().map(|g| g.index).collect::<Vec<_>>(),
                    "peerGroups": hw.peer_groups().iter().map(|g| g.iter().map(|d| d.index).collect::<Vec<_>>()).collect::<Vec<_>>(),
                    "modelGroups": hardware::model_groups(&hw.gpus).iter().map(|g| json!({"name": g.name, "cards": g.cards, "gpus": g.gpus, "vramGB": g.vram_gb})).collect::<Vec<_>>(),
                    "topology": hardware::peer_topology::groups(&hw.gpus).iter().map(|(l, ix)| json!({"label": l, "indices": ix})).collect::<Vec<_>>(),
                    "bandwidth": estimator::bandwidth_gbs(hw.best_gpu()), "decodeEfficiency": estimator::decode_efficiency(hw.best_gpu()),
                    "usableOne": estimator::usable_vram(hw, false, 1),
                    "usableSplit": estimator::usable_vram(hw, true, eligible.len() as i64),
                })
            }
            "Estimator.estimate" => estimate_json(&estimator::estimate(spec(), hw(), i("ctx"), f("kvScale"),
                input["multiGPU"].as_bool().unwrap(), input["tensorSplit"].as_bool().unwrap(), None)),
            "Estimator.estimate(ncmoeOverride)" => estimate_json(&estimator::estimate(spec(), hw(), 16384, 1.0, false, false, Some(i("ncmoe")))),
            "Estimator.prefersHostPlacement" => json!(estimator::prefers_host_placement(spec(), hw(), i("ctx"), 1.0, None)),
            "Estimator.tensorSplitScratchGB" => json!(estimator::tensor_split_scratch_gb(spec(), i("devices"))),
            "Estimator.cardFitCtx" => json!(estimator::card_fit_ctx(spec(), i("perCardVramMB"), i("devices"), i("requested"), f("kvScale"))),
            "ModelSpec.weightsGB" => json!(spec().weights_gb()),
            "Estimator.kvTypeScale" => json!(estimator::kv_type_scale(input.as_str().unwrap())),
            "Estimator.bandwidthGBs" => json!(estimator::bandwidth_gbs(Some(&gpu(input.as_str().unwrap())))),
            "Estimator.decodeEfficiency" => json!(estimator::decode_efficiency(Some(&gpu(input.as_str().unwrap())))),
            "DflashMemoryPlanner.plan" => {
                let p = hardware::dflash_plan(f("vramGB"), f("reserveGB"), f("baseFileGB"), i("baseLayers"), i("ncmoe"), i("ctx"),
                    f("mainKVScale"), f("draftFileGB"), i("draftLayers"), f("draftKVBytesPerToken"));
                json!({"gpuLayers": p.gpu_layers,
                    "estimatedVRAMGB": if p.estimated_vram_gb.is_finite() { json!(p.estimated_vram_gb) } else { json!("inf") },
                    "budgetGB": p.budget_gb})
            }
            _ => return None,
        })
    });
}

#[test]
fn benchmark_results_match_the_swift_app() {
    let cases = load("benchmark-results");
    let results: Vec<BenchResult> = cases
        .iter()
        .filter(|c| c.func == "BenchResult.decode")
        .map(|c| serde_json::from_str(c.input.as_str().unwrap()).unwrap())
        .collect();
    let pairs = |v: &Value| -> BTreeMap<i64, f64> {
        v.as_array().unwrap().iter().map(|p| (p[0].as_i64().unwrap(), p[1].as_f64().unwrap())).collect()
    };
    replay("benchmark-results", |func, input| {
        Some(match func {
            "BenchResult.decode" => {
                let r: BenchResult = serde_json::from_str(input.as_str().unwrap()).unwrap();
                json!({"shortModel": r.short_model(), "quantization": r.quantization(), "configLabel": r.config_label(),
                    "dynamicMoeLabel": r.dynamic_moe_label(), "faLabel": r.fa_label(),
                    "workloadDisplayLine": r.workload_display_line(), "engineIdentityLine": r.engine_identity_line(),
                    "storageLine": r.storage_line(), "encoded": serde_json::to_value(&r).unwrap()})
            }
            "BenchResult.notLikeForLikeReason" => {
                let (a, b) = (input["a"].as_u64().unwrap() as usize, input["b"].as_u64().unwrap() as usize);
                json!(results[a].not_like_for_like_reason(&results[b]))
            }
            "BenchmarkController.vramFraction" => json!(bench::vram_fraction_from_log(input.as_str().unwrap())),
            "BenchmarkOutputBuffer.readable" => json!(bench::readable_output(input.as_str().unwrap())),
            "BenchmarkController.bestSweepCandidate" => {
                json!(bench::best_sweep_candidate(&pairs(&input["pp"]), &pairs(&input["vram"]), input["ceiling"].as_f64().unwrap()))
            }
            "BenchmarkController.sweepHeadroomCandidate" => json!(bench::sweep_headroom_candidate(
                input["lowestSafe"].as_i64().unwrap(), input["cliff"].as_i64(), input["margin"].as_i64().unwrap())),
            _ => return None,
        })
    });
}

/// Launches across machines, splits, card health and companion files (`testRecordEnginePlacement`).
#[test]
fn engine_placement_matches_the_swift_app() {
    use xl_core::hardware::ModelPlacement;
    use xl_core::server::{self, FixedKey, LaunchContext, ModelPrefs, NoTools, ServerSettings};
    let cases = load("engine-placement");
    let dir = std::env::temp_dir().join(format!("xl-core-placement-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for f in cases.iter().find(|c| c.func == "recorder.fixtures").unwrap().output.as_array().unwrap() {
        let p = dir.join(f["path"].as_str().unwrap());
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, settings::base64_decode(f["base64"].as_str().unwrap()).unwrap()).unwrap();
    }
    let fixtures = dir.to_string_lossy().into_owned();
    let fix = |s: &str| s.replace("$FIXTURES", &fixtures);
    let unfix = |s: &str| s.replace(&fixtures, "$FIXTURES");
    let inherited: BTreeMap<String, String> =
        [("HOME", "/Users/test"), ("PATH", "/usr/bin:/bin")].iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    replay("engine-placement", |func, input| {
        if func == "recorder.fixtures" {
            return Some(cases.iter().find(|c| c.func == func).unwrap().output.clone());
        }
        if func != "ServerSettings.launch" {
            return None;
        }
        let hw: HardwareInfo = serde_json::from_value(input["hw"].clone()).unwrap();
        let model = fix(input["model"].as_str().unwrap());
        let set = input["set"].as_object().unwrap();
        let mut prefs = ModelPrefs::default();
        if set.get("contextDraft").and_then(Value::as_bool) == Some(true) {
            prefs.context_draft.insert(model.clone());
        }
        let ctx = LaunchContext {
            hardware: hw,
            excluded_cards: input["excluded"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect(),
            vram: vec![],
            peer_bridge_override: Some(set.get("peerBridge").and_then(Value::as_bool).unwrap_or(false)),
            apple_silicon: false,
            app_version: "0.2.12".into(),
            inherited_env: inherited.clone(),
            merged_path: "/merged/path".into(),
            chat_ui_args: vec![],
            prefs,
            keychain: Box::new(FixedKey("k".into())),
            tools: Box::new(NoTools),
            app_support: dir.join("support"),
        };
        let mut s = ServerSettings {
            server_binary: "/usr/bin/true".into(),
            model_path: model.clone(),
            port: 18099,
            threads: 6,
            ..Default::default()
        };
        for (k, v) in set {
            let b = || v.as_bool().unwrap();
            let i = || v.as_i64().unwrap();
            let st = || v.as_str().unwrap().to_owned();
            match k.as_str() {
                "multiGPU" => s.multi_gpu = b(),
                "multiGPUCount" => s.multi_gpu_count = i(),
                "gpuList" => s.gpu_list = v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect(),
                "gpuIndex" => s.gpu_index = i(),
                "splitMode" => s.split_mode = st(),
                "splitGroupSize" => s.split_group_size = i(),
                "ncmoe" => s.ncmoe = i(),
                "ngl" => s.ngl = i(),
                "ctx" => s.ctx = i(),
                "cacheTypeK" => s.cache_type_k = st(),
                "cacheTypeV" => s.cache_type_v = st(),
                "placement" => {
                    s.placement = match v.as_str().unwrap() {
                        "host" => ModelPlacement::Host,
                        "expertTier" => ModelPlacement::ExpertTier,
                        _ => ModelPlacement::Card,
                    }
                }
                "dynamicMoeEnabled" => s.dynamic_moe_enabled = b(),
                "executionMode" => s.execution_mode = st(),
                "autoKVMode" => s.auto_kv_mode = st(),
                "forcePrivateBuffers" => s.force_private_buffers = b(),
                "faAmd" => s.fa_amd = b(),
                "flashAttn" => s.flash_attn = st(),
                "parallelSlots" => s.parallel_slots = i(),
                "separateKV" => s.separate_kv = b(),
                "defaultReasoning" => s.default_reasoning = st(),
                "defaultMaxTokens" => s.default_max_tokens = i(),
                "reasoningInline" => s.reasoning_inline = b(),
                "embeddings" => s.embeddings = b(),
                "uiMcpProxy" => s.ui_mcp_proxy = b(),
                "localNetworkDiscovery" => s.local_network_discovery = b(),
                "agentToolsEnabled" => s.agent_tools_enabled = b(),
                "jinja" => s.jinja = b(),
                "toolsRuntime" => s.tools_runtime = st(),
                "loadVision" => s.load_vision = b(),
                "imageMaxTokens" => s.image_max_tokens = i(),
                "cacheReuse" => s.cache_reuse = b(),
                "cacheRAM" => s.cache_ram = i(),
                "prefetchExperts" => s.prefetch_experts = b(),
                "mgpuEvents" => s.mgpu_events = b(),
                "mgpuPeer" => s.mgpu_peer = b(),
                "ubatch" => s.ubatch = i(),
                "plannedMode" => s.planned_mode = v.as_str().map(str::to_owned),
                "vramReserveMB" => s.vram_reserve_mb = i(),
                "extraArgs" => s.extra_args = st(),
                "contextDraft" | "peerBridge" => {}
                other => panic!("unknown launch key {other}"),
            }
        }
        let auto_plan = s.uses_auto_plan(&ctx);
        let environment = if auto_plan {
            Value::Null
        } else {
            let env = s.environment(&ctx);
            let mut out = serde_json::Map::new();
            for (k, v) in &env {
                if inherited.get(k) != Some(v) {
                    out.insert(k.clone(), if k == "PATH" { json!("$MERGED_USER_SHELL_PATH") } else { json!(unfix(v)) });
                }
            }
            for k in inherited.keys().filter(|k| !env.contains_key(*k)) {
                out.insert(k.clone(), Value::Null);
            }
            Value::Object(out)
        };
        let opt = |o: Option<String>| o.map_or(Value::Null, |p| json!(unfix(&p)));
        Some(json!({
            "arguments": s.arguments(&ctx).iter().map(|a| unfix(a)).collect::<Vec<_>>(),
            "environment": environment,
            "placement": s.resolve_placement(&ctx).raw(),
            "selected": s.selected_gpu_indices(&ctx).into_iter().collect::<Vec<_>>(),
            "splitDevices": s.split_device_count(&ctx),
            "splitMode": s.effective_split_mode(&ctx),
            "autoPlan": auto_plan,
            "cardFit": s.card_fit(&ctx).map_or(Value::Null, |f| json!({"ctx": f.ctx, "devices": f.devices, "perCardMB": f.per_card_mb, "kv": f.kv})),
            "ubatch": s.effective_ubatch(&ctx),
            "tensorSplit": s.layer_balanced_tensor_split(&ctx),
            "mmproj": opt(server::mmproj_path(&model, &ctx.prefs)),
            "mtpDraft": opt(server::mtp_draft_path(&model)),
            "arch": s.selected_gpu_architecture(&ctx),
        }))
    });
}

/// Conversations on disk (`testRecordConversations`): the store and archive formats round-trip like the 0.2 app's.
#[test]
fn conversations_match_the_swift_app() {
    use xl_core::conversations as cv;
    replay("conversations", |func, input| {
        Some(match func {
            "ChatStore.save" => {
                let src = serde_json::to_vec(&input["conversations"]).unwrap();
                let c = cv::decode_store(&src).unwrap();
                let out: Value = serde_json::from_slice(&cv::encode_store(&c)).unwrap();
                // decode → encode → decode is stable
                assert_eq!(cv::decode_store(&cv::encode_store(&c)).unwrap(), c);
                out
            }
            "ChatStore.saveProjects" => {
                let p = cv::decode_projects(&serde_json::to_vec(&input["projects"]).unwrap()).unwrap();
                serde_json::from_slice(&cv::encode_projects(&p)).unwrap()
            }
            "ChatStore.exportArchiveData" => {
                let c = cv::decode_store(&serde_json::to_vec(&input["conversations"]).unwrap()).unwrap();
                let p = cv::decode_projects(&serde_json::to_vec(&input["projects"]).unwrap()).unwrap();
                let ours = cv::export_archive(&c, &p, input["exportedAt"].as_f64().unwrap());
                // same document; the text differs only in whitespace style and Swift's escaped slashes
                let theirs = cases_output("conversations", func);
                let a: Value = serde_json::from_str(&ours).unwrap();
                let b: Value = serde_json::from_str(theirs.as_str().unwrap()).unwrap();
                if same(&a, &b) { theirs } else { json!(ours) }
            }
            "ChatStore.importArchive" => {
                let (c, p) = cv::import_archive(input.as_str().unwrap().as_bytes()).unwrap();
                json!({
                    "conversations": serde_json::from_slice::<Value>(&cv::encode_store(&c)).unwrap(),
                    "projects": serde_json::from_slice::<Value>(&cv::encode_projects(&p)).unwrap(),
                })
            }
            "ChatMessage.derived" => {
                let id = input.as_str().unwrap();
                let msg = find_message("conversations", id);
                let (thinking, body) = msg.parts();
                let atts = msg.attachments.clone().unwrap_or_default();
                json!({
                    "thinking": thinking, "body": body, "wireContent": msg.wire_content(),
                    "attachmentTokens": atts.iter().map(|a| a.estimated_tokens()).collect::<Vec<_>>(),
                    "mediaKinds": atts.iter().map(|a| a.media_kind()).collect::<Vec<_>>(),
                })
            }
            _ => return None,
        })
    });
}

/// The recorded output of the first case of `func` (for outputs compared as documents, not text).
fn cases_output(family: &str, func: &str) -> Value {
    load(family).into_iter().find(|c| c.func == func).unwrap().output
}

/// A message from any conversation the family's store cases decode.
fn find_message(family: &str, id: &str) -> xl_core::conversations::Message {
    for c in load(family).into_iter().filter(|c| c.func == "ChatStore.save") {
        let list = xl_core::conversations::decode_store(&serde_json::to_vec(&c.input["conversations"]).unwrap()).unwrap();
        if let Some(m) = list.into_iter().flat_map(|c| c.messages).find(|m| m.id == id) {
            return m;
        }
    }
    panic!("no message {id}");
}
