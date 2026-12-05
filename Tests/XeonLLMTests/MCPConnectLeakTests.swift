// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

import XCTest
@testable import XeonLLM

/// A failed stdio initialize must not leave its child process behind.
final class MCPConnectLeakTests: XCTestCase {
    func testFailedConnectStopsTheStdioChild() async throws {
        let service = XeonMCPService()
        let server = MCPServer(name: "leak-probe", url: "", transport: .stdio,
                               timeoutSeconds: 0, command: "/bin/sh",
                               arguments: ["-c", "cat >/dev/null"])
        addTeardownBlock { await service.lastStartedStdio?.stop() }

        do {
            try await service.connect(server)
            XCTFail("a server that never answers must fail initialize")
        } catch {
            // expected
        }

        let started = await service.lastStartedStdio
        let transport = try XCTUnwrap(started)
        let pid = await transport.pid
        var running = await transport.isRunning
        for _ in 0..<20 where running {
            try await Task.sleep(for: .milliseconds(100))
            running = await transport.isRunning
        }
        XCTAssertFalse(running, "child pid \(pid) survived a failed connect")
    }
}