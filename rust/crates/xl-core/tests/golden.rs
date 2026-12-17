// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! Parity gate: replays the cases the 0.2.x Swift app recorded (`XEON_RECORD_DIR=… swift test --filter
//! BehaviourRecorderTests`) and requires the Rust port to give the same output for every one.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use xl_core::{model_name, subtitles};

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
    let cases = load(family);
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
