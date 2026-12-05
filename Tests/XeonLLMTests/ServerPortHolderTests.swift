// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

import XCTest
@testable import XeonLLM

/// The port check may reap only an engine this app left behind, never a live
/// engine owned by another server or app instance.
final class ServerPortHolderTests: XCTestCase {
    func testListedPIDIsReaped() {
        XCTAssertTrue(ServerController.mayReapPortHolder(
            pid: 200, ppid: 1, isOurs: true, lockfilePIDs: [200],
            lastStoppedPID: nil, ownPID: 100))
    }

    func testListedPIDWithUnknownParentIsReaped() {
        XCTAssertTrue(ServerController.mayReapPortHolder(
            pid: 200, ppid: nil, isOurs: true, lockfilePIDs: [200],
            lastStoppedPID: nil, ownPID: 100))
    }

    func testLaunchdAdoptedEngineIsReaped() {
        XCTAssertTrue(ServerController.mayReapPortHolder(
            pid: 200, ppid: 1, isOurs: true, lockfilePIDs: [],
            lastStoppedPID: nil, ownPID: 100))
    }

    func testLastStoppedPIDIsReaped() {
        XCTAssertTrue(ServerController.mayReapPortHolder(
            pid: 200, ppid: 42, isOurs: true, lockfilePIDs: [],
            lastStoppedPID: 200, ownPID: 100))
    }

    func testAnotherAppsEngineIsNeverReaped() {
        XCTAssertFalse(ServerController.mayReapPortHolder(
            pid: 200, ppid: 1, isOurs: false, lockfilePIDs: [200],
            lastStoppedPID: 200, ownPID: 100))
    }

    func testEngineWithALiveNonLaunchdParentIsNeverReaped() {
        XCTAssertFalse(ServerController.mayReapPortHolder(
            pid: 200, ppid: 42, isOurs: true, lockfilePIDs: [],
            lastStoppedPID: nil, ownPID: 100))
    }

    func testOwnLiveProcessIsNeverReaped() {
        XCTAssertFalse(ServerController.mayReapPortHolder(
            pid: 100, ppid: 1, isOurs: true, lockfilePIDs: [100],
            lastStoppedPID: 100, ownPID: 100))
    }
}