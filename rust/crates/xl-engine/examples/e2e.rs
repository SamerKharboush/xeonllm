// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! End-to-end check of the v0.3 launch and chat path against a real engine:
//! settings → ServerSettings arguments/environment → supervised engine → /health → streamed chat → stop.
//!
//! Run only through the GPU queue (`gpu-run.sh`), card 1, with a small model:
//!   GGML_METAL_DEVICE_INDEX=1 gpu-run.sh <log> target/release/examples/e2e <engine> <model.gguf> [port]
//! Prints no environment values.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};
use xl_core::chat::{Conversation, Sampling};
use xl_core::models::{self, Verdict};
use xl_core::server::{FixedKey, LaunchContext, ModelPrefs, NoTools, ServerSettings};
use xl_engine::client::{self, Cancel, ChatRequest};
use xl_engine::process::{self, Engine, LaunchSpec};
use xl_engine::stream;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: e2e <engine> <model.gguf> [port]");
        std::process::exit(2);
    }
    let (engine, model) = (&args[1], &args[2]);
    let port: u16 = args.get(3).and_then(|p| p.parse().ok()).unwrap_or(18431);
    let data = std::env::temp_dir().join(format!("xl-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&data).unwrap();

    let hw = xl_core::detect::detect();
    println!("machine: {} · {} cards", hw.model, hw.gpus.len());
    let found = models::scan(&[std::path::Path::new(model).parent().unwrap().to_path_buf()]);
    let local = found.iter().find(|m| m.path.to_string_lossy() == *model).expect("model in its folder");
    let fit = models::fit(local, &hw, 4096, 1);
    println!("fit: {:?} ({})", fit.verdict, fit.summary);
    if matches!(fit.verdict, Verdict::Unsafe | Verdict::TooBig) {
        eprintln!("refused: unsafe fit");
        std::process::exit(3);
    }

    let inherited: BTreeMap<String, String> = std::env::vars().collect();
    let ctx = LaunchContext {
        hardware: hw.clone(),
        excluded_cards: Default::default(),
        vram: vec![],
        peer_bridge_override: None,
        apple_silicon: false,
        app_version: env!("CARGO_PKG_VERSION").into(),
        merged_path: inherited.get("PATH").cloned().unwrap_or_default(),
        inherited_env: inherited,
        chat_ui_args: vec![],
        prefs: ModelPrefs::default(),
        keychain: Box::new(FixedKey(String::new())),
        tools: Box::new(NoTools),
        app_support: data.clone(),
    };
    // card 1 only: card 0 drives the display (gpu-run.sh enforces the same)
    let mut s = ServerSettings {
        server_binary: engine.clone(),
        model_path: model.clone(),
        port: port as i64,
        ctx: 4096,
        threads: hw.physical_cores,
        gpu_index: 1,
        ..Default::default()
    };
    s.placement = s.resolve_placement(&ctx);
    let args = s.arguments(&ctx);
    println!("placement: {} · args: {}", s.placement.raw(), args.join(" "));
    let spec = LaunchSpec {
        binary: engine.into(),
        args,
        env: s.environment(&ctx),
        port,
        working_dir: None,
        pidfile: Some(data.join("engines.pid")),
        tail_lines: 40,
    };
    let t0 = Instant::now();
    let mut e = Engine::launch(&spec, None).unwrap_or_else(|err| {
        eprintln!("launch failed: {err}");
        std::process::exit(4)
    });
    if let Err(why) = e.wait_ready(Duration::from_secs(300)) {
        eprintln!("not ready: {why}");
        for l in e.tail() {
            eprintln!("  {l}");
        }
        std::process::exit(5);
    }
    println!("ready in {:.1} s (pid {})", t0.elapsed().as_secs_f64(), e.pid());

    let mut conv = Conversation::with_id("E2E00000-0000-0000-0000-000000000001");
    let mut first_ms = None;
    let mut deltas = 0;
    let mut failed = false;
    for q in ["Reply with exactly: hello from xeonllm", "Now count from 1 to 5, separated by commas."] {
        let a = conv.ask(q).unwrap();
        let req = ChatRequest {
            port,
            api_key: None,
            body: conv.request(a, &Sampling { temperature: 0.0, max_tokens: 256 }),
            identity: Some(stream::stream_identity(&conv.id, None)),
            idle_timeout: Duration::from_secs(120),
        };
        let t = Instant::now();
        match client::stream_chat(&req, &Cancel::new(), |_, acc| {
            deltas += 1;
            if first_ms.is_none() && !acc.visible.is_empty() {
                first_ms = Some(t.elapsed().as_millis());
            }
        }) {
            Ok((acc, outcome)) => {
                conv.update_answer(a, &acc.visible, &acc.reasoning);
                conv.finish_answer(a, None, false);
                let rate = acc.timings.as_ref().and_then(|t| t.generation_tokens_per_second());
                println!(
                    "Q: {q}\nA: {}\n   ({:?}, reasoning {} chars, usage {:?}, generation {:?} tok/s, {:.2} s)",
                    acc.visible.trim(),
                    outcome,
                    acc.reasoning.len(),
                    acc.usage,
                    rate.map(|r| (r * 10.0).round() / 10.0),
                    t.elapsed().as_secs_f64()
                );
            }
            Err(err) => {
                println!("Q: {q}\nERROR: {err}");
                failed = true;
            }
        }
    }
    println!("stream events: {deltas}, first visible text after {first_ms:?} ms");
    let t = Instant::now();
    e.stop(Duration::from_secs(5));
    println!("stopped in {:.2} s, exit {:?}", t.elapsed().as_secs_f64(), e.exited().and_then(|s| s.code()));
    let left = process::pidfile::reap_orphans(&data.join("engines.pid"));
    println!("left behind: {}", left.len());
    let _ = std::fs::remove_dir_all(&data);
    std::process::exit(if failed { 1 } else { 0 });
}
