// XeonLLM - run LLMs locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

import XCTest
@testable import XeonLLM

final class EarlyExitRetryTests: XCTestCase {
    func testRetryOnlyForSilentExitOrCrashWhileStartingNotYetRetried() {
        let starting = ServerController.State.starting
        let running = ServerController.State.running

        // starting + clean exit status 0 -> retry (the silent exit of ticket 21)
        XCTAssertTrue(ServerController.shouldRetryEarlyExit(
            state: starting, reason: .exit, status: 0, alreadyRetried: false))
        // starting + nonzero exit -> existing handling, no retry
        XCTAssertFalse(ServerController.shouldRetryEarlyExit(
            state: starting, reason: .exit, status: 1, alreadyRetried: false))
        XCTAssertFalse(ServerController.shouldRetryEarlyExit(
            state: starting, reason: .exit, status: 86, alreadyRetried: false))
        // starting + crash signal (SIGABRT 6, SIGSEGV 11) -> retry
        XCTAssertTrue(ServerController.shouldRetryEarlyExit(
            state: starting, reason: .uncaughtSignal, status: 6, alreadyRetried: false))
        XCTAssertTrue(ServerController.shouldRetryEarlyExit(
            state: starting, reason: .uncaughtSignal, status: 11, alreadyRetried: false))
        // starting + SIGTERM (15) or SIGKILL (9) -> stop, no retry
        XCTAssertFalse(ServerController.shouldRetryEarlyExit(
            state: starting, reason: .uncaughtSignal, status: 15, alreadyRetried: false))
        XCTAssertFalse(ServerController.shouldRetryEarlyExit(
            state: starting, reason: .uncaughtSignal, status: 9, alreadyRetried: false))
        // running -> no retry
        XCTAssertFalse(ServerController.shouldRetryEarlyExit(
            state: running, reason: .uncaughtSignal, status: 11, alreadyRetried: false))
        // already retried -> no retry
        XCTAssertFalse(ServerController.shouldRetryEarlyExit(
            state: starting, reason: .exit, status: 0, alreadyRetried: true))
    }
}