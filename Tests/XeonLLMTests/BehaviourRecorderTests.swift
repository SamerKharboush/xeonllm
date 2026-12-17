// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

import Foundation
import XCTest
@testable import XeonLLM

/// v0.3 ticket 25: records what the 0.2.x app's pure functions return, as JSONL, so the Rust port can replay
/// the same inputs in `cargo test` and must produce the same outputs. Runs only when XEON_RECORD_DIR names a
/// directory; a normal `swift test` skips it. Every line is {"fn", "input", "output"} with sorted keys, and
/// machine-specific values (fixture paths, export time) are normalised, so two recordings on one Mac are
/// byte-identical (the gate).
final class BehaviourRecorderTests: XCTestCase {
    private var outDir: URL!
    private var fixtures: URL!

    override func setUpWithError() throws {
        guard let dir = ProcessInfo.processInfo.environment["XEON_RECORD_DIR"], !dir.isEmpty else {
            throw XCTSkip("set XEON_RECORD_DIR to record the 0.2.x behaviour cases")
        }
        outDir = URL(fileURLWithPath: dir)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        fixtures = FileManager.default.temporaryDirectory.appendingPathComponent("xeon-recorder-fixtures")
        try? FileManager.default.removeItem(at: fixtures)
        try FileManager.default.createDirectory(at: fixtures, withIntermediateDirectories: true)
    }

    override func tearDown() {
        if let fixtures { try? FileManager.default.removeItem(at: fixtures) }
    }

    // MARK: - writer

    private func normalise(_ value: Any) -> Any {
        switch value {
        case let s as String:
            return s.replacingOccurrences(of: fixtures.path, with: "$FIXTURES")
                .replacingOccurrences(of: fixtures.resolvingSymlinksInPath().path, with: "$FIXTURES")
        case let a as [Any]:
            return a.map(normalise)
        case let d as [String: Any]:
            return d.mapValues(normalise)
        case let d as Double where d.isNaN || d.isInfinite:
            return String(d)
        default:
            return value
        }
    }

    private func write(_ file: String, _ cases: [(fn: String, input: Any, output: Any)]) throws {
        var text = ""
        for c in cases {
            let row: [String: Any] = ["fn": c.fn, "input": normalise(c.input), "output": normalise(c.output)]
            let data = try JSONSerialization.data(withJSONObject: row, options: [.sortedKeys, .fragmentsAllowed])
            text += String(decoding: data, as: UTF8.self) + "\n"
        }
        try text.write(to: outDir.appendingPathComponent(file + ".jsonl"), atomically: true, encoding: .utf8)
        XCTAssertFalse(cases.isEmpty, file)
    }

    // MARK: - family 12: subtitles

    func testRecordSubtitles() throws {
        let inputs = [
            "1\n00:00:01,000 --> 00:00:02,500\nHello\n\n2\n00:00:03,000 --> 00:00:04,000\nTwo\nlines",
            "1\r\n00:00:00,000 --> 00:00:01,250\r\nCRLF cue\r\n",
            "garbage\n\n1\n00:01:00,500 --> 00:01:02,000\nafter garbage",
            "",
            "3\n01:02:03,004 --> 01:02:05,006\nlong time ¿ñ? 字幕",
        ]
        var cases: [(String, Any, Any)] = []
        for raw in inputs {
            let cues = SubtitleCue.parseSRT(raw)
            let parsed = cues.map { ["id": $0.id, "start": $0.start, "end": $0.end, "text": $0.text] as [String: Any] }
            cases.append(("SubtitleCue.parseSRT", raw, parsed))
            cases.append(("SubtitleCue.srt", raw, SubtitleCue.srt(cues)))
            cases.append(("SubtitleCue.vtt", raw, SubtitleCue.vtt(cues)))
            cases.append(("SubtitleCue.plainText", raw, SubtitleCue.plainText(cues)))
        }
        for t in [0, 0.001, 1.5, 59.999, 3600, 3725.25, 86399.9994] {
            cases.append(("SubtitleCue.timestamp", ["seconds": t, "decimal": ","], SubtitleCue.timestamp(t, decimal: ",")))
            cases.append(("SubtitleCue.timestamp", ["seconds": t, "decimal": "."], SubtitleCue.timestamp(t, decimal: ".")))
        }
        try write("subtitles", cases.map { (fn: $0.0, input: $0.1, output: $0.2) })
    }

    // MARK: - family 8: model names

    func testRecordModelNames() throws {
        let names = [
            "Qwen3-0.6B-Q8_0", "Qwen3-4B-Q4_K_M", "Qwen3-14B-Q4_K_M", "Nemotron-3.5-Bolt-E4B-Q4_K_M",
            "LFM3-1.7B-F16", "Ternary-Bonsai-2-27B-PQ2_0", "flint-UD-Q5_K_XL", "ornith-1.0-35b-Q6_K",
            "ornith-1.0-35b-Q6_K-expQ4_K", "Qwen3.6-35B-A3B-DFlash-Q8_0", "gpt-oss-20b-mxfp4", "Mixtral-8x7B-v0.1",
            "DeepSeek-V3-0324-UD-IQ1_S", "gemma-3-27b-it-qat", "Llama-3.3-70B-Instruct", "phi-4-mini", "",
            "MiniCPM5-1B", "granite-4.0-h-tiny", "Kimi-K2-Instruct", "moonlight-16b-a3b", "SmolLM3-3B-128K",
        ]
        var cases: [(String, Any, Any)] = []
        for n in names {
            cases.append(("ModelName.family(forText:)", n, ModelName.family(forText: n)))
            cases.append(("ModelName.activeParamsB", n, ModelName.activeParamsB(n) as Any? ?? NSNull()))
            cases.append(("ModelName.looksMoE", n, ModelName.looksMoE(n)))
        }
        let urls = [
            "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
            "https://huggingface.co/leejet/Z-Image-Turbo-GGUF", "https://example.com/model.gguf",
            "hf.co/bartowski/x", "not a url",
        ]
        for u in urls {
            let r = ModelName.parseHuggingFaceURL(u)
            let out: Any = r.map { ["author": $0.author, "repo": $0.repo, "rawRepo": $0.rawRepo] } ?? NSNull()
            cases.append(("ModelName.parseHuggingFaceURL", u, out))
        }
        try write("model-names", cases.map { (fn: $0.0, input: $0.1, output: $0.2) })
    }

    // MARK: - family 1: settings archive (a scratch defaults suite, never the app's own domain)

    /// Family 8, the whole title parser: the picker's title, quantisation, badges, size and family.
    func testRecordModelTitles() throws {
        let names = [
            "Qwen3-0.6B-Q8_0.gguf", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "Qwen3-30B-A3B-Instruct-2507-UD-Q4_K_XL.gguf",
            "Qwen3.6-35B-A3B-DFlash-Q8_0.gguf", "ornith-1.0-35b-Q6_K.gguf", "ornith-1.0-35b-Q6_K-expQ4_K.gguf",
            "flint-UD-Q5_K_XL.gguf", "Ternary-Bonsai-2-27B-PQ2_0.gguf", "Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf",
            "LFM3-1.7B-F16.gguf", "gemma-3-27b-it-qat-Q4_0.gguf", "gemma-3n-E4B-it-Q8_0.gguf",
            "Mixtral-8x7B-Instruct-v0.1.Q5_K_M.gguf", "gpt-oss-20b-MXFP4.gguf", "gpt-oss-120b-mxfp4-00001-of-00003.gguf",
            "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf", "DeepSeek-V3-0324-UD-IQ1_S.gguf", "Llama-3.3-70B-Instruct-IQ2_XS.gguf",
            "Meta-Llama-3.1-8B-Instruct-abliterated.Q4_K_M.gguf", "phi-4-mini-reasoning-Q4_K_M.gguf",
            "MiniCPM5-1B-BF16.gguf", "granite-4.0-h-tiny-Q4_K_M.gguf", "Kimi-K2-Instruct-UD-TQ1_0.gguf",
            "moonlight-16b-a3b-instruct.Q4_K_M.gguf", "SmolLM3-3B-128K-Q4_K_M.gguf", "mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf",
            "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf", "mtp-Qwen3-8B-F16.gguf", "Llava-v1.6-vision-7B.Q4_K_M.gguf",
            "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf", "GLM-4.5-Air-UD-Q2_K_XL.gguf", "QwQ-32B-Q4_K_M.gguf",
            "Qwen_Qwen3-8B-Q6_K.gguf", "bartowski_Qwen3-14B-GGUF_Qwen3-14B-Q4_K_M.gguf", "TinyLlama-1.1B-Chat-v1.0.Q8_0.gguf",
            "Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf", "Devstral-Small-2505-UD-Q4_K_XL.gguf",
            "ERNIE-4.5-21B-A3B-PT-Q4_K_M.gguf", "Ling-mini-2.0-Q4_K_M.gguf", "OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf",
            "uncensored-llama-3-8b.Q4_0.gguf", "Hermes-3-Llama-3.1-8B-REAP-Q4_K_M.gguf", "model.safetensors",
            "70M-test-F32.gguf", "Qwen3-235B-A22B-Thinking-2507-UD-Q2_K_XL-00001-of-00002.gguf", "x",
            "Base-Coder-7B-Chat-q8_0.gguf", "e5-small-v2-f16.gguf", "nomic-embed-text-v1.5.Q8_0.gguf",
        ]
        var cases: [(String, Any, Any)] = []
        for n in names {
            let m = ModelName(n)
            cases.append(("ModelName.init", n, [
                "title": m.title, "quant": m.quant, "badges": m.badges, "display": m.display,
                "paramsB": m.paramsB as Any? ?? NSNull(), "family": m.family,
            ] as [String: Any]))
        }
        try write("model-titles", cases.map { (fn: $0.0, input: $0.1, output: $0.2) })
    }

    func testRecordSettingsArchive() throws {
        let suite = "dev.xeonllm.recorder.\(UUID().uuidString)"
        guard let d = UserDefaults(suiteName: suite) else { throw XCTSkip("no scratch defaults suite") }
        defer { d.removePersistentDomain(forName: suite) }
        let keys = Array(SettingsKeys.resettableOptionKeys.sorted().prefix(24))
        for (i, k) in keys.enumerated() {
            switch i % 4 {
            case 0: d.set(i % 3 == 0, forKey: k)
            case 1: d.set(i * 7, forKey: k)
            case 2: d.set("value-\(i)", forKey: k)
            default: d.set(Double(i) / 4, forKey: k)
            }
        }
        d.set("not exported", forKey: "dev.xeonllm.recorder.unknown")
        let exported = try SettingsArchive.exportData(defaults: d)
        var root = try JSONSerialization.jsonObject(with: exported) as? [String: Any] ?? [:]
        root["exported_at"] = "$TIME"
        var cases: [(String, Any, Any)] = [("SettingsArchive.exportData", ["keys": keys], root)]

        let suite2 = suite + ".import"
        guard let d2 = UserDefaults(suiteName: suite2) else { throw XCTSkip("no scratch defaults suite") }
        defer { d2.removePersistentDomain(forName: suite2) }
        let n = try SettingsArchive.importData(exported, defaults: d2)
        let back = Dictionary(uniqueKeysWithValues: keys.compactMap { k in d2.object(forKey: k).map { (k, "\($0)") } })
        cases.append(("SettingsArchive.importData", ["from": "the export above"], ["count": n, "values": back]))
        for bad in ["{}", "[]", "not json", "{\"config\": 3}"] {
            let r: Any
            do { r = ["count": try SettingsArchive.importData(Data(bad.utf8), defaults: d2)] }
            catch { r = ["error": String(describing: type(of: error)), "message": error.localizedDescription] }
            cases.append(("SettingsArchive.importData", bad, r))
        }
        try write("settings-archive", cases.map { (fn: $0.0, input: $0.1, output: $0.2) })
    }

    // MARK: - family 2: engine launch arguments and environment

    private func gguf(_ name: String, _ values: [(String, UInt32)]) throws -> String {
        var data = Data("GGUF".utf8)
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        func u64(_ v: UInt64) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        func string(_ v: String) { u64(UInt64(v.utf8.count)); data.append(contentsOf: v.utf8) }
        u32(3); u64(0); u64(UInt64(values.count))
        for (k, v) in values { string(k); u32(4); u32(v) }
        let url = fixtures.appendingPathComponent(name)
        try data.write(to: url)
        return url.path
    }

    /// Only what the app adds or changes on top of the inherited environment: the inherited variables
    /// vary by machine and session (and can hold tokens), so they are never recorded. A removed
    /// inherited variable is recorded as null.
    static func launchDelta(_ env: [String: String]) -> [String: Any] {
        let inherited = ProcessInfo.processInfo.environment
        var out: [String: Any] = [:]
        for (k, v) in env where inherited[k] != v && k != "XEON_RECORD_DIR" {
            // PATH is the user's login-shell path merged in (UserShellPath, machine-specific; its own tests cover it)
            if k == "PATH" {
                out[k] = "$MERGED_USER_SHELL_PATH"
            } else if let old = inherited[k], !old.isEmpty, v.contains(old) {
                out[k] = v.replacingOccurrences(of: old, with: "$" + k)
            } else {
                out[k] = v
            }
        }
        for k in inherited.keys where env[k] == nil { out[k] = NSNull() }
        return out
    }

    func testRecordEngineLaunch() throws {
        let dense = try gguf("Dense-8B-Q4_K_M.gguf", [("llama.block_count", 36), ("llama.attention.head_count", 32)])
        let moe = try gguf("Moe-35B-A3B-Q6_K.gguf", [("qwen35moe.block_count", 40), ("qwen35moe.expert_count", 256),
                                                    ("qwen35moe.expert_used_count", 8)])
        var cases: [(String, Any, Any)] = []
        for model in [dense, moe] {
            for (ngl, ncmoe) in [(99, 0), (99, 24), (0, 0), (20, 0)] {
                for ctx in [4096, 16384, 32768] {
                    for (fa, k, v) in [("auto", "f16", "f16"), ("on", "q8_0", "q8_0"), ("off", "q4_0", "f16")] {
                        for (noMmap, mlock, extra) in [(true, false, ""), (false, true, "--top-k 20")] {
                            let s = ServerSettings(serverBinary: "/usr/bin/true", modelPath: model, port: 18099,
                                                   ngl: ngl, ncmoe: ncmoe, ctx: ctx, threads: 6, flashAttn: fa,
                                                   noMmap: noMmap, jinja: true, vramReserveMB: 1024, gpuIndex: -1,
                                                   extraArgs: extra, cacheTypeK: k, cacheTypeV: v, mlock: mlock)
                            let input: [String: Any] = ["model": model, "ngl": ngl, "ncmoe": ncmoe, "ctx": ctx,
                                                        "flashAttn": fa, "cacheTypeK": k, "cacheTypeV": v,
                                                        "noMmap": noMmap, "mlock": mlock, "extraArgs": extra]
                            cases.append(("ServerSettings.arguments", input, s.arguments))
                            cases.append(("ServerSettings.environment", input, Self.launchDelta(s.environment)))
                        }
                    }
                }
            }
        }
        for (mode, fallback) in [(false, true), (true, false), (false, false)] {
            cases.append(("ServerSettings.loadMode", ["noMmap": mode, "mlock": fallback],
                          ServerSettings.loadMode(noMmap: mode, mlock: fallback) as Any? ?? NSNull()))
        }
        for csv in [nil, "", "0", "1", "0,1", "1,0", "a,1", " 0 , 1 "] as [String?] {
            cases.append(("ServerSettings.gpuList(fromCSV:)", csv as Any? ?? NSNull(), ServerSettings.gpuList(fromCSV: csv)))
        }
        for t in [512, 4096, 16384, 32768, 131072, 262144] {
            cases.append(("ServerSettings.contextLabel", t, ServerSettings.contextLabel(t)))
        }
        try write("engine-launch", cases.map { (fn: $0.0, input: $0.1, output: $0.2) })
    }

    // MARK: - family 13: image engine pure rules

    func testRecordImageRules() throws {
        var cases: [(String, Any, Any)] = []
        for o in [nil, "", "vae=cpu", "clip=cpu,unet=mtl1", "t5xxl=cpu, tae = mtl0", "junk"] as [String?] {
            cases.append(("ImageGenerator.splitBackendSpec", o as Any? ?? NSNull(),
                          ImageGenerator.splitBackendSpec(overriding: o)))
        }
        for m in ImageGenCatalog.models {
            for (w, h) in [(512, 512), (512, 768), (1024, 1024)] {
                for discrete in [true, false] {
                    cases.append(("ImageGPUGuard.allowsImage", ["model": m.name, "w": w, "h": h, "discrete": discrete],
                                  ImageGPUGuard.allowsImage(modelName: m.name, width: w, height: h, discrete: discrete)))
                }
            }
            cases.append(("ImageGenModel.steps", ["model": m.name, "requested": 20], m.steps(20)))
            cases.append(("ImageGenModel.residentGB", m.name, m.residentGB))
        }
        try write("image-rules", cases.map { (fn: $0.0, input: $0.1, output: $0.2) })
    }
}
