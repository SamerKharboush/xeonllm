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
            // the resolved path first: it contains the unresolved one (/private/var/... against /var/...)
            // Foundation's resolvingSymlinksInPath drops /private again, so ask realpath(3)
            let real = realpath(fixtures.path, nil).map { p in defer { free(p) }; return String(cString: p) } ?? fixtures.path
            return s.replacingOccurrences(of: real, with: "$FIXTURES")
                .replacingOccurrences(of: fixtures.resolvingSymlinksInPath().path, with: "$FIXTURES")
                .replacingOccurrences(of: fixtures.path, with: "$FIXTURES")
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

    // MARK: - family 3a: the chat stream as the app reads it

    func testRecordChatStream() async throws {
        func chunk(_ o: [String: Any]) -> String {
            "data: " + String(decoding: try! JSONSerialization.data(withJSONObject: o, options: [.sortedKeys]), as: UTF8.self)
        }
        func delta(_ d: [String: Any], finish: String? = nil) -> String {
            var c: [String: Any] = ["index": 0, "delta": d]
            if let finish { c["finish_reason"] = finish }
            return chunk(["choices": [c]])
        }
        let scripts: [(String, String)] = [
            ("plain", [delta(["role": "assistant"]), delta(["content": "Hel"]), delta(["content": "lo"]),
                       delta([:], finish: "stop"),
                       chunk(["choices": [], "usage": ["prompt_tokens": 12, "completion_tokens": 2],
                              "timings": ["cache_n": 3, "prompt_n": 9, "prompt_ms": 120.5, "predicted_n": 2, "predicted_ms": 40.0,
                                          "draft_n": 8, "draft_n_accepted": 6]]),
                       "data: [DONE]"].joined(separator: "\n\n") + "\n\n"),
            ("reasoning+crlf", [chunk(["prompt_progress": ["processed": 50, "total": 200]]),
                                chunk(["prompt_progress": ["processed": 250, "total": 200]]),
                                delta(["reasoning_content": "think "]), delta(["reasoning_content": ""]),
                                delta(["content": "line\u{2028}two"]), delta(["content": "é"], finish: "length"),
                                "data: [DONE]"].joined(separator: "\r\n\r\n") + "\r\n"),
            ("tools", [delta(["tool_calls": [["index": 0, "id": "call_1", "type": "function", "function": ["name": "get_", "arguments": "{\"q\":"]]]]),
                       delta(["tool_calls": [["index": 0, "function": ["name": "weather", "arguments": "\"Madrid\"}"]]]]),
                       delta(["tool_calls": [["index": 2, "function": ["name": "later", "arguments": "{}"]]]]),
                       delta(["tool_calls": [["function": ["arguments": "x"]]]]),
                       delta(["tool_calls": [] as [Any]]),
                       delta([:], finish: "tool_calls")].joined(separator: "\n\n")),
            ("gpu error", [delta(["content": "par"]),
                           chunk(["error": ["type": "engine_gpu_error", "message": "compute error on MTL0"]])].joined(separator: "\n\n")),
            ("gpu error by message", chunk(["error": ["type": "server_error", "message": "XEON_GUARD non-finite logits at token 3"]])),
            ("context overflow", chunk(["error": ["type": "exceed_context_size_error", "message": "too big",
                                                  "n_prompt_tokens": 40000, "n_ctx": 32768]])),
            ("string error", chunk(["error": "model unloaded"])),
            ("empty error", chunk(["error": ["message": ""]])),
            ("junk", "event: ping\n: comment\ndata: {not json\ndata: [1,2]\ndata:no-space\n\ndata: " + "{\"timings\":{\"prompt_ms\":5}}" + "\n"),
            ("no trailing newline", delta(["content": "end"])),
        ]
        var cases: [(String, Any, Any)] = []
        for (name, body) in scripts {
            var acc = ChatStreamAccumulator()
            var events: [[String: Any]] = []
            var error: Any = NSNull()
            let bytes = AsyncStream<UInt8> { c in for b in Array(body.utf8) { c.yield(b) }; c.finish() }
            do {
                for try await line in bytes.streamLines {
                    if let e = try acc.consume(line) {
                        events.append(["content": e.receivedContent, "toolCall": e.receivedToolCall,
                                       "progress": e.progress as Any? ?? NSNull(), "completed": e.completed])
                    } else {
                        events.append(["ignored": line])
                    }
                }
            } catch let e as StreamError {
                error = ["message": e.message, "fromServer": e.fromServer, "gpu": e.gpu,
                         "contextTokens": e.contextTokens as Any? ?? NSNull()]
            }
            let t = acc.timings
            cases.append(("ChatStreamAccumulator.consume", ["name": name, "body": body], [
                "events": events, "error": error, "reasoning": acc.reasoning, "visible": acc.visible,
                "usage": acc.usage.map { [$0.prompt, $0.completion] } as Any? ?? NSNull(),
                "timings": t.map { ["cachedTokens": $0.cachedTokens as Any? ?? NSNull(), "promptTokens": $0.promptTokens as Any? ?? NSNull(),
                                    "promptMilliseconds": $0.promptMilliseconds as Any? ?? NSNull(),
                                    "generatedTokens": $0.generatedTokens as Any? ?? NSNull(),
                                    "generationMilliseconds": $0.generationMilliseconds as Any? ?? NSNull(),
                                    "promptTokensPerSecond": $0.promptTokensPerSecond as Any? ?? NSNull(),
                                    "generationTokensPerSecond": $0.generationTokensPerSecond as Any? ?? NSNull()] } as Any? ?? NSNull(),
                "mtpAccept": acc.mtpAccept as Any? ?? NSNull(), "finishReason": acc.finishReason as Any? ?? NSNull(),
                "toolCalls": acc.toolCalls.map { ["serverID": $0.serverID as Any? ?? NSNull(), "name": $0.name, "arguments": $0.arguments] },
            ]))
        }
        for (prompt, completion, maxTokens, context) in [(100, 50, 0, 151), (100, 50, 0, 4096), (100, 50, 64, 4096), (100, 64, 64, 4096)] {
            cases.append(("ChatStore.cutByContext", ["prompt": prompt, "completion": completion, "maxTokens": maxTokens, "context": context],
                          ChatStore.cutByContext(usage: (prompt, completion), maxTokens: maxTokens, context: context)))
        }
        for (cid, model) in [("6F9619FF-8B86-D011-B42D-00C04FC964FF", nil), ("6F9619FF-8B86-D011-B42D-00C04FC964FF", "qwen/a b&c=d+e?f#g")] as [(String, String?)] {
            let identity = ChatStreamIdentity.value(conversationID: UUID(uuidString: cid)!, model: model)
            cases.append(("ChatStreamIdentity", ["conversationID": cid, "model": model as Any? ?? NSNull()], [
                "identity": identity,
                "resume": ChatStreamIdentity.resumeURL(port: 18099, identity: identity, from: 42)?.absoluteString as Any? ?? NSNull(),
                "stop": ChatStreamIdentity.stopURL(port: 18099, identity: identity)?.absoluteString as Any? ?? NSNull(),
            ]))
        }
        try write("chat-stream", cases.map { (fn: $0.0, input: $0.1, output: $0.2) })
    }

    // MARK: - family 9: benchmark results

    func testRecordBenchmarkResults() throws {
        let stored: [String] = [
            // 0.1.x shape: no workload sizes, raw llama-bench
            #"{"id":"6F9619FF-8B86-D011-B42D-00C04FC964FF","date":786000000,"model":"Qwen3-8B-Q4_K_M.gguf","ncmoe":0,"pp":412.5,"tg":51.2}"#,
            #"{"id":"6F9619FF-8B86-D011-B42D-00C04FC96400","date":786000100.5,"model":"Qwen3.6-35B-A3B-Q6_K.gguf","ncmoe":24,"pp":37.5,"tg":7.8,"ctk":"q8_0","ctv":"q8_0","engine":"bundled","fa":"amd-gpu","gpu":"Split · 2 GPUs","peer":true,"ppN":2048,"tgN":256,"depth":4096,"engineSha16":"0123456789abcdef","ubatch":1024,"batch":1024,"splitMode":"layer","device":"0,1","threads":12,"appVersion":"0.2.12"}"#,
            #"{"id":"6F9619FF-8B86-D011-B42D-00C04FC96401","date":786000200,"model":"Ornith-1.0-35B-A3B-Q4_K_M.gguf","ncmoe":30,"dmoeK":4,"dynamicMoe":"dmoe_bounded","pp":27.7,"tg":7.8,"kind":"real","accept":0.734,"tgN":200,"depth":0,"fa":"standard-cpu","engine":"custom","shared":true}"#,
            #"{"id":"6F9619FF-8B86-D011-B42D-00C04FC96402","date":786000300,"model":"LFM3-1.7B-F16.gguf","ncmoe":12,"dynamicMoe":"legacy_offload","pp":225.9,"tg":19.5,"kind":"real","depth":512,"fa":"off","ctk":"f16","ctv":"q4_0"}"#,
            #"{"id":"6F9619FF-8B86-D011-B42D-00C04FC96403","date":786000400,"model":"MiniCPM5-1B-Q8_0.gguf","ncmoe":0,"dmoeK":2,"pp":680.1,"tg":59.7,"fa":"standard-auto","ppN":512,"tgN":128,"appVersion":null}"#,
            #"{"id":"6F9619FF-8B86-D011-B42D-00C04FC96404","date":786000500,"model":"x","ncmoe":0,"dynamicMoe":"full_gpu","pp":1,"tg":1,"fa":"weird"}"#,
        ]
        let decoder = JSONDecoder()
        var results: [BenchResult] = []
        var cases: [(String, Any, Any)] = []
        for json in stored {
            let r = try decoder.decode(BenchResult.self, from: Data(json.utf8))
            results.append(r)
            let back = try JSONSerialization.jsonObject(with: JSONEncoder().encode(r))
            cases.append(("BenchResult.decode", json, [
                "shortModel": r.shortModel, "quantization": r.quantization, "configLabel": r.configLabel,
                "dynamicMoeLabel": r.dynamicMoeLabel as Any? ?? NSNull(), "faLabel": r.faLabel as Any? ?? NSNull(),
                "workloadDisplayLine": r.workloadDisplayLine, "engineIdentityLine": r.engineIdentityLine,
                "storageLine": r.storageLine, "encoded": back,
            ]))
        }
        for (i, a) in results.enumerated() {
            for (j, b) in results.enumerated() where i != j {
                cases.append(("BenchResult.notLikeForLikeReason", ["a": i, "b": j], a.notLikeForLikeReason(vs: b) as Any? ?? NSNull()))
            }
        }
        let logs = [
            "ggml_metal_init: AMD FirePro D700 - 6143 MiB free\nload_tensors: MTL0_Private model buffer size =  4403.49 MiB\nllama_kv_cache: MTL0_Private KV buffer size =   576.00 MiB\nllama_context: MTL0_Private compute buffer size =   304.75 MiB\n",
            "device 0 - 12271 MiB free\nMTL0_Private model buffer size = 7000 MiB\nMTL0_Private RS buffer size = 12.5 MiB\n",
            "no buffers here",
            "AMD - 0 MiB free\nMTL0_Private model buffer size = 100.0 MiB",
            "x - 6000 MiB free\nMTL0_Private model buffer size = 0.0 MiB",
        ]
        for log in logs {
            cases.append(("BenchmarkController.vramFraction", log, BenchmarkController.vramFraction(fromLog: log) as Any? ?? NSNull()))
        }
        let table = "| model | size | params | backend | ngl | ot | test | t/s |\n| --- | --- | --- | --- | --- | --- | --- | --- |\n| qwen35moe 35B | 26 GiB | 35 B | Metal | 99 | " + ServerSettings.expertsOnHostOverride + "     | pp512 | 37.50 ± 0.20 |\n| x | y | z | Metal | 99 | none | tg128 | 7.80 ± 0.01 |"
        cases.append(("BenchmarkOutputBuffer.readable", table, BenchmarkOutputBuffer.readable(table)))
        cases.append(("BenchmarkOutputBuffer.readable", "plain", BenchmarkOutputBuffer.readable("plain")))
        for (pp, vram, ceiling) in [([0: 30.0, 10: 41.0, 20: 39.0], [0: 0.99, 10: 0.92, 20: 0.80], 0.95),
                                    ([4: 10.0], [4: 1.0], 0.9), ([:], [:], 0.9), ([1: 5.0, 2: 6.0], [:], 0.9)] as [([Int: Double], [Int: Double], Double)] {
            cases.append(("BenchmarkController.bestSweepCandidate",
                          ["pp": pp.map { [$0.key, $0.value] }.sorted { ($0[0] as! Int) < ($1[0] as! Int) },
                           "vram": vram.map { [$0.key, $0.value] }.sorted { ($0[0] as! Int) < ($1[0] as! Int) }, "ceiling": ceiling],
                          BenchmarkController.bestSweepCandidate(pp: pp, vram: vram, ceiling: ceiling) as Any? ?? NSNull()))
        }
        for (low, cliff, margin) in [(10, nil, 3), (10, 12, 3), (10, 30, 3), (10, 9, 3), (0, nil, 0)] as [(Int, Int?, Int)] {
            cases.append(("BenchmarkController.sweepHeadroomCandidate", ["lowestSafe": low, "cliff": cliff as Any? ?? NSNull(), "margin": margin],
                          BenchmarkController.sweepHeadroomCandidate(lowestSafe: low, cliff: cliff, margin: margin)))
        }
        try write("benchmark-results", cases.map { (fn: $0.0, input: $0.1, output: $0.2) })
    }

    // MARK: - family 10: hardware -> estimate

    static let recorderMachines: [(String, HardwareInfo)] = {
        func hw(_ cpu: String, ram: Double, _ gpus: [GPUDevice]) -> HardwareInfo {
            HardwareInfo(cpuBrand: cpu, physicalCores: 12, logicalCores: 24, ramGB: ram, arch: "x86_64",
                         model: "Mac Pro (MacPro6,1)", osVersion: "macOS 12.7", gpus: gpus)
        }
        let d700 = { (i: Int) in GPUDevice(index: i, name: "AMD FirePro D700", vramMB: 6144, supportsBF16: false) }
        return [
            ("1x D700, 64 GB", hw("Intel(R) Xeon(R) CPU E5-2697 v2 @ 2.70GHz", ram: 64, [d700(0)])),
            ("2x D700, 64 GB", hw("Intel(R) Xeon(R) CPU E5-2697 v2 @ 2.70GHz", ram: 64, [d700(0), d700(1)])),
            ("2x D700, 16 GB", hw("Intel(R) Xeon(R) CPU E5-1650 v2 @ 3.50GHz", ram: 16, [d700(0), d700(1)])),
            ("Vega II Duo x2", hw("Intel(R) Xeon(R) W-3245 CPU @ 3.20GHz", ram: 192, [
                GPUDevice(index: 0, name: "AMD Radeon Pro Vega II Duo", vramMB: 32752, peerGroupID: 7, peerCount: 1),
                GPUDevice(index: 1, name: "AMD Radeon Pro Vega II Duo", vramMB: 32752, peerGroupID: 7, peerCount: 1),
                GPUDevice(index: 2, name: "AMD Radeon Pro Vega II Duo", vramMB: 32752, peerGroupID: 9, peerCount: 1),
                GPUDevice(index: 3, name: "AMD Radeon Pro Vega II Duo", vramMB: 32752, peerGroupID: 9, peerCount: 1)])),
            ("RX 6700 XT", hw("Intel(R) Core(TM) i9-9900K CPU @ 3.60GHz", ram: 32, [
                GPUDevice(index: 0, name: "AMD Radeon RX 6700 XT", vramMB: 12272)])),
            ("RX 580 + iGPU + eGPU", hw("Intel(R) Core(TM) i7-8700B CPU @ 3.20GHz", ram: 32, [
                GPUDevice(index: 0, name: "Intel(R) UHD Graphics 630", vramMB: 1536, isIntegrated: true),
                GPUDevice(index: 1, name: "AMD Radeon RX 580", vramMB: 8192, isExternal: true)])),
            ("M2 Max", HardwareInfo(cpuBrand: "Apple M2 Max", physicalCores: 12, logicalCores: 12, ramGB: 64, arch: "arm64",
                                    model: "Mac (Mac14,6)", osVersion: "macOS 15.5 Sequoia",
                                    gpus: [GPUDevice(index: 0, name: "Apple M2 Max", vramMB: 49152)])),
            ("no GPU", hw("Intel(R) Xeon(R) CPU E5-2697 v2 @ 2.70GHz", ram: 32, [])),
        ]
    }()

    static let recorderSpecs: [(String, ModelSpec)] = [
        ("dense 0.6B", ModelSpec(fileGB: 0.6, paramsB: 0.6, layers: 28, isMoE: false, kvBytesPerToken: 114688)),
        ("dense 8B", ModelSpec(fileGB: 4.7, paramsB: 8, layers: 36, isMoE: false, kvBytesPerToken: 147456)),
        ("dense 14B", ModelSpec(fileGB: 8.4, paramsB: 14.8, layers: 40, isMoE: false, kvBytesPerToken: 163840)),
        ("dense 27B Q8", ModelSpec(fileGB: 26.6, paramsB: 27, layers: 64, isMoE: false)),
        ("dense 70B", ModelSpec(fileGB: 40, paramsB: 70, layers: 80, isMoE: false)),
        ("moe 35B Q6", ModelSpec(fileGB: 26.5, paramsB: 35, layers: 40, isMoE: true, activeParamsB: 3, kvBytesPerToken: 20480,
                                 expertGB: 24.8)),
        ("moe 30B Q4 no split", ModelSpec(fileGB: 17.3, paramsB: 30.5, layers: 48, isMoE: true)),
        ("moe 235B", ModelSpec(fileGB: 132, paramsB: 235, layers: 94, isMoE: true, activeParamsB: 22)),
        ("lazy table", ModelSpec(fileGB: 12, paramsB: 8, layers: 30, isMoE: false, lazyGB: 6)),
    ]

    static func estimateJSON(_ e: MemoryEstimate) -> [String: Any] {
        ["vramGB": e.vramGB, "ramGB": e.ramGB, "suggestedNcmoe": e.suggestedNcmoe, "level": e.level.rawValue,
         "expectedSpeed": e.expectedSpeed, "placement": e.placement.rawValue]
    }

    static func machineJSON(_ hw: HardwareInfo) -> [String: Any] {
        ["cpuBrand": hw.cpuBrand, "physicalCores": hw.physicalCores, "logicalCores": hw.logicalCores, "ramGB": hw.ramGB,
         "arch": hw.arch, "model": hw.model, "osVersion": hw.osVersion,
         "gpus": hw.gpus.map { g in
             ["index": g.index, "name": g.name, "vramMB": g.vramMB, "isExternal": g.isExternal, "isIntegrated": g.isIntegrated,
              "peerGroupID": Int(g.peerGroupID), "peerCount": g.peerCount, "supportsBF16": g.supportsBF16] as [String: Any]
         }]
    }

    static func specJSON(_ s: ModelSpec) -> [String: Any] {
        ["fileGB": s.fileGB, "paramsB": s.paramsB, "layers": s.layers, "isMoE": s.isMoE, "activeParamsB": s.activeParamsB,
         "kvBytesPerToken": s.kvBytesPerToken, "expertGB": s.expertGB, "lazyGB": s.lazyGB]
    }

    func testRecordHardwareEstimates() throws {
        var cases: [(String, Any, Any)] = []
        cases.append(("recorder.machines", NSNull(), Self.recorderMachines.map { ["name": $0.0, "hw": Self.machineJSON($0.1)] }))
        cases.append(("recorder.specs", NSNull(), Self.recorderSpecs.map { ["name": $0.0, "spec": Self.specJSON($0.1)] }))
        for (mName, hw) in Self.recorderMachines {
            cases.append(("HardwareInfo.summary", mName, [
                "cpuShortName": hw.cpuShortName, "vramGB": hw.vramGB, "combinedVramGB": hw.combinedVramGB,
                "bestGPU": hw.bestGPU?.index as Any? ?? NSNull(), "splitEligible": hw.splitEligibleGPUs.map(\.index),
                "peerGroups": hw.peerGroups.map { $0.map(\.index) },
                "modelGroups": HardwareInfo.modelGroups(of: hw.gpus).map { ["name": $0.name, "cards": $0.cards, "gpus": $0.gpus, "vramGB": $0.vramGB] },
                "topology": GPUPeerTopology.groups(of: hw.gpus).map { ["label": $0.label, "indices": $0.indices] },
                "bandwidth": Estimator.bandwidthGBs(of: hw.bestGPU), "decodeEfficiency": Estimator.decodeEfficiency(of: hw.bestGPU),
                "usableOne": Estimator.usableVRAM(hw: hw, splitting: false, devices: 1),
                "usableSplit": Estimator.usableVRAM(hw: hw, splitting: true, devices: hw.splitEligibleGPUs.count),
            ]))
            for (sName, spec) in Self.recorderSpecs {
                for ctx in [4096, 32768] {
                    for (kv, multi, tensor) in [(1.0, false, false), (0.53, true, false), (0.3, true, true)] {
                        let input: [String: Any] = ["machine": mName, "spec": sName, "ctx": ctx, "kvScale": kv,
                                                    "multiGPU": multi, "tensorSplit": tensor]
                        cases.append(("Estimator.estimate", input, Self.estimateJSON(
                            Estimator.estimate(spec: spec, hw: hw, ctx: ctx, kvScale: kv, multiGPU: multi, tensorSplit: tensor))))
                    }
                    cases.append(("Estimator.prefersHostPlacement", ["machine": mName, "spec": sName, "ctx": ctx],
                                  Estimator.prefersHostPlacement(spec: spec, hw: hw, ctx: ctx)))
                }
                cases.append(("Estimator.estimate(ncmoeOverride)", ["machine": mName, "spec": sName, "ncmoe": 12],
                              Self.estimateJSON(Estimator.estimate(spec: spec, hw: hw, ncmoeOverride: 12))))
            }
        }
        for (sName, spec) in Self.recorderSpecs {
            for devices in [1, 2, 3, 4, 8] {
                cases.append(("Estimator.tensorSplitScratchGB", ["spec": sName, "devices": devices],
                              Estimator.tensorSplitScratchGB(spec: spec, devices: devices)))
            }
            for (vram, devices, req, kv) in [(6144, 1, 32768, 1.0), (6144, 2, 32768, 1.0), (6144, 2, 16384, 0.53),
                                             (12272, 1, 131072, 0.3), (0, 1, 8192, 1.0), (6144, 1, 2048, 1.0)] {
                cases.append(("Estimator.cardFitCtx", ["spec": sName, "perCardVramMB": vram, "devices": devices,
                                                       "requested": req, "kvScale": kv],
                              Estimator.cardFitCtx(spec: spec, perCardVramMB: vram, devices: devices, requested: req, kvScale: kv)))
            }
            cases.append(("ModelSpec.weightsGB", sName, spec.weightsGB))
        }
        for t in ["f16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0", "iq4_nl", "turbo3", "bogus"] {
            cases.append(("Estimator.kvTypeScale", t, Estimator.kvTypeScale(t)))
        }
        for name in ["AMD FirePro D700", "AMD Radeon Pro Vega II Duo", "AMD Radeon Pro Vega 64X", "AMD Radeon VII",
                     "AMD Radeon RX 6900 XT", "AMD Radeon RX 6600", "AMD Radeon Pro W5700X", "AMD Radeon RX 7900 XTX",
                     "Apple M4 Max", "Apple M1", "AMD Radeon Pro 580X", "NVIDIA GeForce GTX 1080"] {
            let g = GPUDevice(index: 0, name: name, vramMB: 8192)
            cases.append(("Estimator.bandwidthGBs", name, Estimator.bandwidthGBs(of: g)))
            cases.append(("Estimator.decodeEfficiency", name, Estimator.decodeEfficiency(of: g)))
        }
        for (vram, reserve, base, layers, ncmoe, ctx, kv, dFile, dLayers, dKV) in [
            (6.0, 1.0, 4.7, 36, 0, 8192, 1.0, 0.6, 5, 16384.0), (6.0, 1.0, 17.3, 48, 30, 16384, 0.53, 0.9, 8, 32768.0),
            (32.0, 1.5, 17.3, 48, 0, 32768, 1.0, 0.9, 8, 32768.0), (6.0, 6.0, 4.7, 36, 0, 8192, 1.0, 0.6, 5, 16384.0),
            (12.0, 1.0, 9.0, 40, 10, 65536, 0.3, 1.2, 0, 0), (12.0, 1.0, 9.0, 40, 10, 4096, 0.3, 1.2, 12, 8192.0),
        ] as [(Double, Double, Double, Int, Int, Int, Double, Double, Int, Double)] {
            let p = DflashMemoryPlanner.plan(vramGB: vram, reserveGB: reserve, baseFileGB: base, baseLayers: layers, ncmoe: ncmoe,
                                             ctx: ctx, mainKVScale: kv, draftFileGB: dFile, draftLayers: dLayers,
                                             draftKVBytesPerToken: dKV)
            cases.append(("DflashMemoryPlanner.plan", ["vramGB": vram, "reserveGB": reserve, "baseFileGB": base, "baseLayers": layers,
                                                       "ncmoe": ncmoe, "ctx": ctx, "mainKVScale": kv, "draftFileGB": dFile,
                                                       "draftLayers": dLayers, "draftKVBytesPerToken": dKV],
                          ["gpuLayers": p.gpuLayers as Any? ?? NSNull(),
                           "estimatedVRAMGB": p.estimatedVRAMGB.isFinite ? p.estimatedVRAMGB as Any : "inf", "budgetGB": p.budgetGB]))
        }
        try write("hardware-estimates", cases.map { (fn: $0.0, input: $0.1, output: $0.2) })
    }

    // MARK: - family 14: GGUF headers

    /// A GGUF byte builder for the header cases: typed metadata, then tensor descriptors.
    private struct GGUFBytes {
        var data = Data()
        mutating func u8(_ v: UInt8) { data.append(v) }
        mutating func u16(_ v: UInt16) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        mutating func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        mutating func u64(_ v: UInt64) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        mutating func str(_ v: String) { u64(UInt64(v.utf8.count)); data.append(contentsOf: v.utf8) }
        enum V { case u8(UInt8), i8(Int8), u16(UInt16), i16(Int16), u32(UInt32), i32(Int32), f32(Float), bool(Bool),
                 s(String), u64(UInt64), i64(Int64), f64(Double), ints(UInt32, [UInt64]), strs([String]), floats([Float]) }
        mutating func kv(_ k: String, _ v: V) {
            str(k)
            switch v {
            case .u8(let x): u32(0); u8(x)
            case .i8(let x): u32(1); u8(UInt8(bitPattern: x))
            case .u16(let x): u32(2); u16(x)
            case .i16(let x): u32(3); u16(UInt16(bitPattern: x))
            case .u32(let x): u32(4); u32(x)
            case .i32(let x): u32(5); u32(UInt32(bitPattern: x))
            case .f32(let x): u32(6); u32(x.bitPattern)
            case .bool(let x): u32(7); u8(x ? 1 : 0)
            case .s(let x): u32(8); str(x)
            case .u64(let x): u32(10); u64(x)
            case .i64(let x): u32(11); u64(UInt64(bitPattern: x))
            case .f64(let x): u32(12); u64(x.bitPattern)
            case .ints(let t, let xs):
                u32(9); u32(t); u64(UInt64(xs.count))
                for x in xs {
                    switch t { case 0, 1, 7: u8(UInt8(truncatingIfNeeded: x)); case 2, 3: u16(UInt16(truncatingIfNeeded: x))
                    case 4, 5: u32(UInt32(truncatingIfNeeded: x)); default: u64(x) }
                }
            case .strs(let xs): u32(9); u32(8); u64(UInt64(xs.count)); for x in xs { str(x) }
            case .floats(let xs): u32(9); u32(6); u64(UInt64(xs.count)); for x in xs { u32(x.bitPattern) }
            }
        }
        static func file(_ kvs: [(String, V)], tensors: [(String, [UInt64], UInt32, UInt64)] = [], version: UInt32 = 3,
                         tensorCount: UInt64? = nil, padTo: Int = 0) -> Data {
            var b = GGUFBytes()
            b.data.append(contentsOf: Array("GGUF".utf8)); b.u32(version)
            b.u64(tensorCount ?? UInt64(tensors.count)); b.u64(UInt64(kvs.count))
            for (k, v) in kvs { b.kv(k, v) }
            for (name, dims, type, offset) in tensors {
                b.str(name); b.u32(UInt32(dims.count)); for d in dims { b.u64(d) }; b.u32(type); b.u64(offset)
            }
            if b.data.count < padTo { b.data.append(Data(count: padTo - b.data.count)) }
            return b.data
        }
    }

    func testRecordGGUFHeaders() throws {
        typealias G = GGUFBytes
        let blocks: [(String, [UInt64], UInt32, UInt64)] = [
            ("token_embd.weight", [4096, 32000], 12, 0),
            ("blk.0.attn_q.weight", [4096, 4096], 12, 1 << 24),
            ("blk.0.ffn_up_exps.weight", [4096, 1408, 64], 14, 1 << 25),
            ("blk.0.ffn_down_exps.scale", [64], 0, 3 << 24),
            ("blk.1.attn_q.weight", [4096, 4096], 30, 1 << 26),
            ("blk.1.ffn_gate_exps.weight", [4096, 1408, 64], 45, 5 << 24),
            ("blk.40.nextn.eh_proj.weight", [8192, 4096], 8, 6 << 24),
            ("per_layer_token_embd.weight", [8960, 262144], 1, 7 << 24),
        ]
        let files: [(String, Data, UInt64)] = [
            ("scalars", G.file([("general.architecture", .s("qwen35moe")), ("general.name", .s("Qwen3.5 35B A3B")),
                                ("qwen35moe.block_count", .u32(40)), ("qwen35moe.context_length", .u64(262144)),
                                ("qwen35moe.expert_count", .u16(256)), ("qwen35moe.expert_used_count", .u8(8)),
                                ("qwen35moe.rope.freq_base", .f32(1e6)), ("general.file_type", .u32(18)),
                                ("neg.i8", .i8(-3)), ("pos.i8", .i8(5)), ("neg.i16", .i16(-300)), ("neg.i32", .i32(-1)),
                                ("pos.i64", .i64(77)), ("neg.i64", .i64(-77)), ("f64", .f64(0.5)), ("flag", .bool(true)),
                                ("general.alignment", .u32(64))], tensorCount: 4 * 40), 0),
            ("per-layer-heads", G.file([("general.architecture", .s("gemma4")), ("gemma4.block_count", .u32(6)),
                                        ("gemma4.attention.head_count", .ints(5, [8, 8, 16, 8, 8, 16])),
                                        ("gemma4.attention.head_count_kv", .ints(4, [2, 2, 4, 2, 2, 4])),
                                        ("gemma4.attention.sliding_window_pattern", .ints(7, [1, 1, 0, 1, 1, 0])),
                                        ("gemma4.rope.scales", .floats([1, 2, 3])), ("gemma4.long", .ints(4, Array(repeating: 1, count: 5000))),
                                        ("gemma4.wide", .ints(10, [1, UInt64(1) << 40]))]), 0),
            ("tokenizer-first", G.file([("general.architecture", .s("llama")), ("llama.block_count", .u32(32)),
                                        ("tokenizer.ggml.tokens", .strs(["a", "b", "general.fake"])),
                                        ("tokenizer.ggml.model", .s("gpt2")), ("general.file_type", .u32(15)),
                                        ("general.url", .s("https://example.org/m")), ("general.quantized_by", .s("someone")),
                                        ("general.repo_url", .s("https://huggingface.co/a/b"))]), 0),
            ("deepseek-no-experts-key", G.file([("general.architecture", .s("DeepSeek2")), ("deepseek2.block_count", .u32(61))]), 0),
            ("zero-experts", G.file([("general.architecture", .s("deepseek2")), ("deepseek2.expert_count", .u32(0))]), 0),
            ("unknown-filetype", G.file([("general.file_type", .u32(99)), ("x.block_count", .u32(0))]), 0),
            ("tensors", G.file([("general.architecture", .s("qwen35moe")), ("qwen35moe.block_count", .u32(2)),
                                ("general.alignment", .u32(32))], tensors: blocks), (7 << 24) + (5 << 30)),
            ("tensors-default-align", G.file([("general.architecture", .s("llama"))], tensors: Array(blocks.prefix(3))), 1 << 26),
            ("version-1", G.file([("a", .u32(1))], version: 1), 0),
            ("bad-magic", Data("GGML".utf8) + Data(count: 28), 0),
            ("truncated", G.file([("general.architecture", .s("llama")), ("llama.block_count", .u32(32))]).prefix(40), 0),
            ("empty", Data(), 0),
        ]
        let keys = ["general.architecture", "general.name", "general.url", "general.repo_url", "general.quantized_by",
                    "tokenizer.ggml.model", "general.source.url"]
        let suffixes = ["block_count", "context_length", "expert_count", "expert_used_count", "attention.head_count",
                        "attention.head_count_kv", "neg.i8", "pos.i8", "neg.i16", "neg.i32", "pos.i64", "neg.i64",
                        "flag", "general.alignment", "wide", "long", "qwen35moe.context_length"]
        var cases: [(String, Any, Any)] = []
        for (name, data, fileSize) in files {
            let input: [String: Any] = ["name": name, "base64": data.base64EncodedString(), "fileSize": fileSize]
            if let m = GGUFMetadataCache.parse(from: data) {
                var out: [String: Any] = [:]
                out["strings"] = Dictionary(uniqueKeysWithValues: keys.compactMap { k in m.string(for: k).map { (k, $0) } })
                out["uint32"] = Dictionary(uniqueKeysWithValues: suffixes.compactMap { k in m.uint32(forSuffix: k).map { (k, Int($0)) } })
                out["uint32Max"] = Dictionary(uniqueKeysWithValues: suffixes.compactMap { k in m.uint32Max(forSuffix: k).map { (k, Int($0)) } })
                out["tensorCount"] = m.tensorCount.map { Int($0) } as Any? ?? NSNull()
                out["holdsWholeLayers"] = m.holdsWholeLayers
                out["fileTypeLabel"] = m.fileTypeLabel as Any? ?? NSNull()
                out["trainedContext"] = m.trainedContext as Any? ?? NSNull()
                out["isMoE"] = m.isMoE
                cases.append(("GGUFMetadataCache.parse", input, out))
            } else {
                cases.append(("GGUFMetadataCache.parse", input, NSNull()))
            }
            let split = GGUFMetadataCache.weightSplit(from: data, fileSize: fileSize)
            cases.append(("GGUFMetadataCache.weightSplit", input,
                          split.map { ["expertBytes": Int($0.expertBytes), "lazyBytes": Int($0.lazyBytes)] } as Any? ?? NSNull()))
            let url = fixtures.appendingPathComponent("hdr-\(name).gguf")
            try data.write(to: url)
            let f = GGUFMetadataCache.tensorFlags(at: url.path)
            cases.append(("GGUFMetadataCache.tensorFlags", input, [
                "hasNextNTensor": f.hasNextNTensor, "hasTurboQuantTensor": f.hasTurboQuantTensor,
                "hasBF16Tensor": f.hasBF16Tensor, "hasExpertScaleTensor": f.hasExpertScaleTensor,
                "expertBytesPerLayer": Int(f.expertBytesPerLayer), "otherBytesPerLayer": Int(f.otherBytesPerLayer),
            ]))
            cases.append(("GGUFMetadataCache.hasNextNTensor", input, GGUFMetadataCache.hasNextNTensor(at: url.path)))
        }
        try write("gguf-headers", cases.map { (fn: $0.0, input: $0.1, output: $0.2) })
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

    // MARK: - family 2b: launch placement across machines, splits and companion files

    /// Applies a recorded settings delta. The same keys drive the Rust replay.
    static func applyLaunchDelta(_ set: [String: Any], to s: inout ServerSettings) {
        for (k, v) in set {
            switch k {
            case "multiGPU": s.multiGPU = v as! Bool
            case "multiGPUCount": s.multiGPUCount = v as! Int
            case "gpuList": s.gpuList = v as! [Int]
            case "gpuIndex": s.gpuIndex = v as! Int
            case "splitMode": s.splitMode = v as! String
            case "splitGroupSize": s.splitGroupSize = v as! Int
            case "ncmoe": s.ncmoe = v as! Int
            case "ngl": s.ngl = v as! Int
            case "ctx": s.ctx = v as! Int
            case "cacheTypeK": s.cacheTypeK = v as! String
            case "cacheTypeV": s.cacheTypeV = v as! String
            case "placement": s.placement = ModelPlacement(rawValue: v as! String)!
            case "dynamicMoeEnabled": s.dynamicMoeEnabled = v as! Bool
            case "executionMode": s.executionMode = v as! String
            case "autoKVMode": s.autoKVMode = v as! String
            case "forcePrivateBuffers": s.forcePrivateBuffers = v as! Bool
            case "faAmd": s.faAmd = v as! Bool
            case "flashAttn": s.flashAttn = v as! String
            case "parallelSlots": s.parallelSlots = v as! Int
            case "separateKV": s.separateKV = v as! Bool
            case "defaultReasoning": s.defaultReasoning = v as! String
            case "defaultMaxTokens": s.defaultMaxTokens = v as! Int
            case "reasoningInline": s.reasoningInline = v as! Bool
            case "embeddings": s.embeddings = v as! Bool
            case "uiMcpProxy": s.uiMcpProxy = v as! Bool
            case "localNetworkDiscovery": s.localNetworkDiscovery = v as! Bool
            case "agentToolsEnabled": s.agentToolsEnabled = v as! Bool
            case "jinja": s.jinja = v as! Bool
            case "toolsRuntime": s.toolsRuntime = v as! String
            case "loadVision": s.loadVision = v as! Bool
            case "imageMaxTokens": s.imageMaxTokens = v as! Int
            case "cacheReuse": s.cacheReuse = v as! Bool
            case "cacheRAM": s.cacheRAM = v as! Int
            case "prefetchExperts": s.prefetchExperts = v as! Bool
            case "mgpuEvents": s.mgpuEvents = v as! Bool
            case "mgpuPeer": s.mgpuPeer = v as! Bool
            case "ubatch": s.ubatch = v as! Int
            case "plannedMode": s.plannedMode = v as? String
            case "vramReserveMB": s.vramReserveMB = v as! Int
            case "extraArgs": s.extraArgs = v as! String
            case "contextDraft", "peerBridge": break
            default: fatalError("unknown launch key \(k)")
            }
        }
    }

    func testRecordEnginePlacement() throws {
        typealias G = GGUFBytes
        var files: [(String, Data)] = []
        func put(_ rel: String, _ data: Data) throws -> String {
            let url = fixtures.appendingPathComponent(rel)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url)
            files.append((rel, data))
            return url.path
        }
        let dense = try put("p/Dense-8B-Q4_K_M.gguf", G.file([("llama.block_count", .u32(36)), ("llama.attention.head_count", .u32(32))]))
        let q14 = try put("p/Qwen3-14B-Q4_K_M.gguf", G.file([
            ("general.architecture", .s("qwen3")), ("qwen3.block_count", .u32(40)), ("qwen3.attention.head_count", .u32(40)),
            ("qwen3.attention.head_count_kv", .u32(8)), ("qwen3.attention.key_length", .u32(128)),
            ("qwen3.attention.value_length", .u32(128))]))
        let q35 = try put("p/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf", G.file([
            ("general.architecture", .s("qwen35moe")), ("qwen35moe.block_count", .u32(40)),
            ("qwen35moe.expert_count", .u32(256)), ("qwen35moe.expert_used_count", .u32(8)),
            ("qwen35moe.attention.head_count", .u32(16)), ("qwen35moe.attention.head_count_kv", .u32(2)),
            ("qwen35moe.attention.key_length", .u32(256)), ("qwen35moe.attention.value_length", .u32(256)),
            ("qwen35moe.full_attention_interval", .u32(4))],
            tensors: [("blk.0.attn_q.weight", [256, 256], 0, 0), ("blk.0.ffn_up_exps.weight", [256, 256, 16], 0, 1 << 20)]))
        let lfm = try put("p/LFM3-1.7B-F16.gguf", G.file([("general.architecture", .s("lfm3")), ("lfm3.block_count", .u32(16)),
                                                          ("general.file_type", .u32(1))]))
        let vision = try put("v/Visionmodel-7B-Q4_K_M.gguf", G.file([("general.architecture", .s("llama")),
                                                                    ("llama.embedding_length", .u32(2048)), ("llama.block_count", .u32(28))]))
        _ = try put("v/mmproj-Visionmodel-7B-Q4_K_M.gguf", G.file([("clip.vision.projection_dim", .u32(2048))],
                                                                  tensors: [("v.blk.0.attn_q.weight", [64, 64], 30, 0)]))
        _ = try put("v/mmproj-Other-F16.gguf", G.file([("clip.vision.projection_dim", .u32(4096))]))
        let vision2 = try put("v2/Gemma-3-4B-It-Q4_K_M.gguf", G.file([("general.architecture", .s("gemma3")),
                                                                     ("gemma3.embedding_length", .u32(2560))]))
        _ = try put("v2/mmproj-gemma-3-4b-F16.gguf", G.file([("clip.vision.projection_dim", .u32(2560))]))
        let mtp = try put("m/Qwen9-4B-Q4_K_M.gguf", G.file([("general.architecture", .s("qwen3")),
                                                           ("qwen3.embedding_length", .u32(2560)), ("qwen3.block_count", .u32(36))],
                                                          padTo: 8192))
        _ = try put("m/mtp-Qwen9-4B-Q8_0.gguf", G.file([("general.architecture", .s("qwen3")), ("qwen3.embedding_length", .u32(2560)),
                                                       ("qwen3.nextn_predict_layers", .u32(1))]))
        let dflash = try put("d/Dense-4B-Q4_K_M.gguf", G.file([("llama.block_count", .u32(36))], padTo: 65536))
        _ = try put("d/Dense-4B-Q4_K_M.dflash.gguf", G.file([
            ("llama.block_count", .u32(4)), ("llama.attention.head_count_kv", .u32(8)),
            ("llama.attention.key_length", .u32(128)), ("llama.attention.value_length", .u32(128))]))

        var cases: [(String, Any, Any)] = []
        cases.append(("recorder.fixtures", NSNull(), files.map { ["path": $0.0, "base64": $0.1.base64EncodedString()] }))

        let machines = Dictionary(uniqueKeysWithValues: Self.recorderMachines)
        let deltas: [[String: Any]] = [
            [:], ["multiGPU": true], ["multiGPU": true, "multiGPUCount": 2], ["gpuList": [0, 1]],
            ["multiGPU": true, "splitMode": "tensor"], ["multiGPU": true, "splitMode": "tensor", "splitGroupSize": 2],
            ["multiGPU": true, "ncmoe": 4], ["gpuIndex": 1], ["placement": "host"], ["placement": "expertTier", "gpuIndex": 0],
            ["dynamicMoeEnabled": true], ["dynamicMoeEnabled": true, "executionMode": "full", "autoKVMode": "q8_0", "ngl": -1],
            ["ngl": -1], ["ngl": -1, "vramReserveMB": 2048], ["forcePrivateBuffers": true, "faAmd": false, "flashAttn": "on"],
            ["faAmd": false, "flashAttn": "off"], ["parallelSlots": 4], ["parallelSlots": 4, "separateKV": true],
            ["defaultReasoning": "high", "defaultMaxTokens": 4096, "reasoningInline": true, "embeddings": true,
             "uiMcpProxy": true, "localNetworkDiscovery": true],
            ["defaultReasoning": "off"], ["agentToolsEnabled": true, "jinja": false, "toolsRuntime": "docker:img"],
            ["loadVision": false], ["imageMaxTokens": 256], ["cacheReuse": false, "cacheRAM": 0],
            ["prefetchExperts": false, "ncmoe": 8], ["ncmoe": 8],
            ["mgpuEvents": false, "mgpuPeer": false, "multiGPU": true, "splitMode": "tensor"],
            ["contextDraft": true], ["contextDraft": true, "ncmoe": 8], ["ubatch": 1024], ["plannedMode": "full_gpu"],
            ["ctx": 32768], ["ctx": 65536, "cacheTypeK": "q8_0", "cacheTypeV": "q8_0"],
            ["peerBridge": true, "multiGPU": true, "splitMode": "tensor"],
            ["extraArgs": "XEON_DMOE_REPEATABLE=0 GGML_METAL_DEVICE_INDEX=1 --top-k 20"],
        ]
        let main: [(String, [String], [Set<Int>])] = [
            ("2x D700, 64 GB", [dense, q14, q35, lfm], [[], [0]]),
            ("1x D700, 64 GB", [dense, q14, q35], [[]]),
            ("Vega II Duo x2", [dense, q14, q35, lfm], [[]]),
            ("RX 580 + iGPU + eGPU", [dense, q14, q35], [[]]),
        ]
        let companion: [(String, [String], [Set<Int>])] = [
            ("2x D700, 64 GB", [vision, vision2, mtp, dflash], [[]]),
            ("RX 6700 XT", [vision, mtp, dflash], [[]]),
        ]
        defer {
            ServerController.setGPUsForTesting(nil)
            CardHealth.setExcludedForTesting(nil)
            ServerSettings.peerBridgeOverride = nil
            ServerSettings.contextDraftEnabledOverride = nil
        }
        func record(_ machine: String, _ model: String, _ excluded: Set<Int>, _ delta: [String: Any]) {
            let hw = machines[machine]!
            ServerController.setGPUsForTesting(hw.gpus)
            CardHealth.setExcludedForTesting(excluded)
            ServerSettings.peerBridgeOverride = delta["peerBridge"] as? Bool ?? false
            let draft = delta["contextDraft"] as? Bool ?? false
            ServerSettings.contextDraftEnabledOverride = { _ in draft }
            var s = ServerSettings(serverBinary: "/usr/bin/true", modelPath: model, port: 18099, ngl: 99, ncmoe: 0, ctx: 16384,
                                   threads: 6, flashAttn: "auto", noMmap: true, jinja: true, vramReserveMB: 0, gpuIndex: -1,
                                   extraArgs: "", cacheTypeK: "f16", cacheTypeV: "f16", mlock: false)
            Self.applyLaunchDelta(delta, to: &s)
            // The plan file and the expert tier's free-VRAM pick touch Application Support and the live cards,
            // so those launches keep their arguments only.
            let autoPlan = s.usesAutoPlan
            let fit = s.cardFit
            let output: [String: Any] = [
                "arguments": s.arguments,
                "environment": autoPlan ? NSNull() : Self.launchDelta(s.environment) as Any,
                "placement": s.resolvePlacement(on: hw).rawValue,
                "selected": s.selectedGPUIndices.sorted(),
                "splitDevices": s.splitDeviceCount,
                "splitMode": s.effectiveSplitMode,
                "autoPlan": autoPlan,
                "cardFit": fit.map { ["ctx": $0.ctx, "devices": $0.devices, "perCardMB": $0.perCardMB, "kv": $0.kv] as [String: Any] }
                    as Any? ?? NSNull(),
                "ubatch": s.effectiveUbatch as Any? ?? NSNull(),
                "tensorSplit": s.layerBalancedTensorSplit as Any? ?? NSNull(),
                "mmproj": ServerSettings.mmprojPath(forModel: model) as Any? ?? NSNull(),
                "mtpDraft": ServerSettings.mtpDraftPath(forModel: model) as Any? ?? NSNull(),
                "arch": s.selectedGPUArchitecture as Any? ?? NSNull(),
            ]
            let input: [String: Any] = ["machine": machine, "hw": Self.machineJSON(hw), "model": model,
                                        "excluded": excluded.sorted(), "set": delta]
            cases.append(("ServerSettings.launch", input, output))
        }
        for (machine, models, exclusions) in main {
            for model in models { for excluded in exclusions { for delta in deltas { record(machine, model, excluded, delta) } } }
        }
        for (machine, models, exclusions) in companion {
            for model in models {
                for excluded in exclusions {
                    for delta in deltas.prefix(4) + [["loadVision": false], ["gpuIndex": 0], ["ctx": 65536]] {
                        record(machine, model, excluded, delta)
                    }
                }
            }
        }
        try write("engine-placement", cases.map { (fn: $0.0, input: $0.1, output: $0.2) })
    }

    // MARK: - family 6: conversations on disk

    /// A conversations.json as the 0.2 app writes it (JSONEncoder defaults: dates as seconds since 2001), with every
    /// optional field the model knows, nested tool calls, branches, an archived block, a draft and a project.
    static let conversationsFixture = #"""
    [{"id":"6F9619FF-8B86-D011-B42D-00C04FC964FF","title":"Rust rewrite","created":787708800.5,"updated":787712400.25,
      "summary":"Talked about the port.","summarizedCount":2,"pinned":true,"projectID":"11111111-2222-3333-4444-555555555555",
      "systemPrompt":"Be brief.","workingDirectory":"/Users/test/work","contextUsed":1234,"contextUsedAt":4,
      "kept":["line kept"],"enabledToolNames":["sympy_solve"],
      "archived":[{"id":"AAAAAAAA-0000-0000-0000-000000000001","from":0,"to":2,"note":"old context","date":787709000}],
      "draft":{"text":"half typed","attachments":[],"imageURIs":["data:image/png;base64,iVBORw0K"]},
      "activeBranchID":"BBBBBBBB-0000-0000-0000-000000000002",
      "branches":[{"id":"BBBBBBBB-0000-0000-0000-000000000001","name":"Branch 1","created":787709100,
                   "messages":[{"id":"CCCCCCCC-0000-0000-0000-000000000001","role":"user","content":"First try","date":787709101}]},
                  {"id":"BBBBBBBB-0000-0000-0000-000000000002","name":"Branch 2","created":787709200,
                   "messages":[{"id":"CCCCCCCC-0000-0000-0000-000000000002","role":"user","content":"Second try","date":787709201}]}],
      "messages":[
        {"id":"CCCCCCCC-0000-0000-0000-000000000002","role":"user","content":"Second try","date":787709201,
         "attachments":[{"id":"DDDDDDDD-0000-0000-0000-000000000001","name":"notes.md","content":"# Notes\nhello","byteCount":13,
                         "digest":"abc"},
                        {"id":"DDDDDDDD-0000-0000-0000-000000000002","name":"clip.wav","content":"","mimeType":"audio/wav",
                         "dataURI":"data:audio/wav;base64,UklGRg==","byteCount":8,"durationSeconds":1.5}],
         "imageURIs":["data:image/jpeg;base64,/9j/4AAQ"]},
        {"id":"CCCCCCCC-0000-0000-0000-000000000003","role":"assistant","content":"<think>Plan it.</think>\n\nHere is the plan.",
         "date":787709260.75,"genSpeed":59.6,"mtpAccept":0.71,"model":"Qwen3-8B-Q4_K_M",
         "timings":{"cachedTokens":10,"promptTokens":50,"promptMilliseconds":120.5,"generatedTokens":163,
                    "generationMilliseconds":2734.5,"timeToFirstTokenMilliseconds":626},
         "toolCalls":[{"id":"EEEEEEEE-0000-0000-0000-000000000001","serverID":"call_1","name":"sympy_solve",
                       "arguments":"{\"eq\":\"x^2-4\"}","result":"[-2, 2]","state":"completed","accepted":true,
                       "startedAt":787709250,"finishedAt":787709251.5,"summary":"solved"}],
         "interim":"Let me compute.","kept":"x = ±2","rawOutput":"raw"},
        {"id":"CCCCCCCC-0000-0000-0000-000000000004","role":"assistant","content":"<think>unfinished","date":787709300}
      ]},
     {"id":"7F9619FF-8B86-D011-B42D-00C04FC964FF","title":"Empty","messages":[],"created":787700000,"updated":787700000}]
    """#

    /// The oldest layout still on disks: no optional fields at all.
    static let legacyConversations = #"""
    [{"id":"8F9619FF-8B86-D011-B42D-00C04FC964FF","title":"Old","created":700000000,"updated":700000001,
      "messages":[{"id":"CCCCCCCC-0000-0000-0000-0000000000AA","role":"user","content":"hi","date":700000000},
                  {"id":"CCCCCCCC-0000-0000-0000-0000000000AB","role":"assistant","content":"hello","date":700000001}]}]
    """#

    static let projectsFixture = #"""
    [{"id":"11111111-2222-3333-4444-555555555555","name":"v0.3","systemPrompt":"Port faithfully.","workingDirectory":"/w",
      "pinned":true,"collapsed":false,"created":787700000}]
    """#

    func testRecordConversations() throws {
        var cases: [(String, Any, Any)] = []
        func json(_ data: Data) throws -> Any { try JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed]) }
        let plain = JSONDecoder()
        let conversations = try plain.decode([Conversation].self, from: Data(Self.conversationsFixture.utf8))
        let projects = try plain.decode([ChatProject].self, from: Data(Self.projectsFixture.utf8))
        let legacy = try plain.decode([Conversation].self, from: Data(Self.legacyConversations.utf8))

        // conversations.json / projects.json as the store writes them
        cases.append(("ChatStore.save", ["conversations": try json(Data(Self.conversationsFixture.utf8))],
                      try json(JSONEncoder().encode(conversations))))
        cases.append(("ChatStore.saveProjects", ["projects": try json(Data(Self.projectsFixture.utf8))],
                      try json(JSONEncoder().encode(projects))))
        cases.append(("ChatStore.save", ["conversations": try json(Data(Self.legacyConversations.utf8))],
                      try json(JSONEncoder().encode(legacy))))

        // the export archive: pretty, sorted, ISO-8601 dates (exportArchiveData)
        let iso = JSONEncoder()
        iso.outputFormatting = [.prettyPrinted, .sortedKeys]
        iso.dateEncodingStrategy = .iso8601
        var archive = ChatArchive(conversations: conversations, projects: projects)
        archive.exportedAt = Date(timeIntervalSinceReferenceDate: 787720000)
        let archiveData = try iso.encode(archive)
        cases.append(("ChatStore.exportArchiveData", ["conversations": try json(Data(Self.conversationsFixture.utf8)),
                                                       "projects": try json(Data(Self.projectsFixture.utf8)),
                                                       "exportedAt": 787720000],
                      String(decoding: archiveData, as: UTF8.self)))
        // and back: an archive decodes to the same store
        let isoDecoder = JSONDecoder()
        isoDecoder.dateDecodingStrategy = .iso8601
        let back = try isoDecoder.decode(ChatArchive.self, from: archiveData)
        cases.append(("ChatStore.importArchive", String(decoding: archiveData, as: UTF8.self),
                      ["conversations": try json(JSONEncoder().encode(back.conversations)),
                       "projects": try json(JSONEncoder().encode(back.projects))]))

        // what the chat derives from a stored message
        for m in conversations[0].messages + legacy[0].messages {
            let parts = m.parts
            cases.append(("ChatMessage.derived", m.id.uuidString, [
                "thinking": parts.thinking as Any? ?? NSNull(), "body": parts.body, "wireContent": m.wireContent,
                "attachmentTokens": (m.attachments ?? []).map(\.estimatedTokens),
                "mediaKinds": (m.attachments ?? []).map { $0.mediaKind as Any? ?? NSNull() },
            ] as [String: Any]))
        }
        try write("conversations", cases.map { (fn: $0.0, input: $0.1, output: $0.2) })
    }

    // MARK: - family 13: image engine pure rules

    /// The whole image catalog as data: v0.3 embeds this file as its catalog, so nothing is retyped.
    func testRecordImageCatalog() throws {
        func kind(_ k: ImageGenComponent.Kind) -> String { "\(k)" }
        let models: [[String: Any]] = ImageGenCatalog.models.map { m in
            [
                "name": m.name, "detail": m.detail, "defaultSteps": m.defaultSteps, "cfgScale": m.cfgScale,
                "minVRAMGB": m.minVRAMGB, "recommendable": m.recommendable, "maxLongEdge": m.maxLongEdge,
                "displayMaxLongEdge": m.displayMaxLongEdge, "nativeLongEdge": m.nativeLongEdge,
                "trainedSquareOnly": m.trainedSquareOnly, "attnVRAMSq": m.attnVRAMSq, "halfPartials": m.halfPartials,
                "maxReferenceImages": m.maxReferenceImages, "referenceResolution": m.referenceResolution,
                "extraArgs": m.extraArgs, "largeVAETile": m.largeVAETile as Any? ?? NSNull(), "sigmas": m.sigmas,
                "components": m.components.map { c in
                    ["kind": kind(c.kind), "urlString": c.urlString, "fileName": c.fileName, "sizeGB": c.sizeGB,
                     "formerFileNames": c.formerFileNames] as [String: Any]
                },
            ]
        }
        try write("image-catalog", [(fn: "ImageGenCatalog.models", input: NSNull(), output: models)])
    }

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
