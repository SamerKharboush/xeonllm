// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

import XCTest
@testable import XeonLLM

/// Tickets 38 and 39: on a card without unified memory only the measured image configurations run.
final class ImageGPUGuardTests: XCTestCase {
    private let sd15 = ImageGenCatalog.sd15.name
    private let zImage = ImageGenCatalog.zImageTurbo.name

    func testSD15AtOrBelow512RunsOnADiscreteCard() {
        XCTAssertTrue(ImageGPUGuard.allowsImage(modelName: sd15, width: 512, height: 512, discrete: true))
        XCTAssertTrue(ImageGPUGuard.allowsImage(modelName: sd15, width: 384, height: 384, discrete: true))
    }

    func testSD15AboveTheMeasuredSizeIsRefusedOnADiscreteCard() {
        XCTAssertFalse(ImageGPUGuard.allowsImage(modelName: sd15, width: 768, height: 768, discrete: true))
        XCTAssertFalse(ImageGPUGuard.allowsImage(modelName: sd15, width: 512, height: 576, discrete: true))
    }

    func testZImageAtOrBelow512RunsAndAboveIsRefusedOnADiscreteCard() {
        XCTAssertTrue(ImageGPUGuard.allowsImage(modelName: zImage, width: 512, height: 512, discrete: true))
        XCTAssertFalse(ImageGPUGuard.allowsImage(modelName: zImage, width: 1024, height: 1024, discrete: true))
        XCTAssertFalse(ImageGPUGuard.allowsImage(modelName: zImage, width: 512, height: 768, discrete: true))
    }

    func testOnlyZImageGetsTheCostBoundedAttentionSplit() {
        XCTAssertEqual(ImageGPUGuard.splitEnvironment(forModel: zImage)["XEON_SD_FA_MAX_GMAC"], "0.25")
        XCTAssertNil(ImageGPUGuard.splitEnvironment(forModel: sd15)["XEON_SD_FA_MAX_GMAC"])
        for (key, value) in ImageGPUGuard.splitEnvironment {
            XCTAssertEqual(ImageGPUGuard.splitEnvironment(forModel: zImage)[key], value, key)
            XCTAssertEqual(ImageGPUGuard.splitEnvironment(forModel: sd15)[key], value, key)
        }
    }

    func testEveryOtherCatalogModelAndCustomAreRefusedOnADiscreteCard() {
        for model in ImageGenCatalog.models where model.name != sd15 && model.name != zImage {
            XCTAssertFalse(ImageGPUGuard.allowsImage(modelName: model.name, width: 512, height: 512, discrete: true), model.name)
        }
        XCTAssertFalse(ImageGPUGuard.allowsImage(modelName: "Custom", width: 512, height: 512, discrete: true))
    }

    func testUnifiedMemoryIsNotRestricted() {
        for model in ImageGenCatalog.models {
            XCTAssertTrue(ImageGPUGuard.allowsImage(modelName: model.name, width: 1024, height: 1024, discrete: false), model.name)
        }
    }

    // v0.3 ticket 27: on a D700 pair the display card computed Z-Image's text encoder wrong
    private let display = ImageGPUGuard.Card(discrete: true, headless: false)
    private let headless = ImageGPUGuard.Card(discrete: true, headless: true)

    func testZImageOnTheDisplayCardMovesItsEncoderToTheHeadlessCard() {
        let p = ImageGPUGuard.placement(modelName: zImage, gpuIndex: 0, auxGPUIndex: -1,
                                        cards: [display, headless], defaultIndex: 0)
        XCTAssertEqual(p.gpu, 0); XCTAssertEqual(p.aux, 1)
        // the system default (-1) is the display card on a Mac Pro
        let d = ImageGPUGuard.placement(modelName: zImage, gpuIndex: -1, auxGPUIndex: -1,
                                        cards: [display, headless], defaultIndex: 0)
        XCTAssertEqual(d.gpu, 0); XCTAssertEqual(d.aux, 1)
    }

    func testPlacementLeavesEveryOtherCaseAsPicked() {
        func same(_ model: String, _ gpu: Int, _ aux: Int, _ cards: [ImageGPUGuard.Card], file: StaticString = #filePath, line: UInt = #line) {
            let p = ImageGPUGuard.placement(modelName: model, gpuIndex: gpu, auxGPUIndex: aux, cards: cards, defaultIndex: 0)
            XCTAssertEqual(p.gpu, gpu, file: file, line: line); XCTAssertEqual(p.aux, aux, file: file, line: line)
        }
        same(zImage, 1, -1, [display, headless])          // already on the headless card
        same(zImage, 0, 1, [display, headless])           // the user chose the encoder card
        same(zImage, 0, -1, [display])                    // no headless card to move to
        same(zImage, 0, -1, [display, display])
        same(sd15, 0, -1, [display, headless])            // SD 1.5 was byte-identical on the display card
        let unified = ImageGPUGuard.Card(discrete: false, headless: false)
        same(zImage, 0, -1, [unified, headless])          // unified memory is not affected
    }

    func testTheRefusalCodeHasItsOwnMessage() {
        XCTAssertFalse(ImageGPUGuard.message.isEmpty)
        XCTAssertNotEqual(ImageGPUGuard.code, ImageGPUGuard.message)
    }
}
