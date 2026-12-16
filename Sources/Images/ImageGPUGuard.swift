// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

import Foundation
import Metal

/// The image engine runs only the configurations whose GPU work was measured safe on a card without
/// unified memory (tickets 38 and 39).
///
/// One Metal command buffer that runs for seconds on a FirePro D700 hangs the GPU past the watchdog,
/// and the Mac panics. image/0068 cuts each graph into buffers of at most a few nodes, and image/0069
/// splits single heavy kernels (attention, convolution, linear layers) into slices, so no buffer
/// holds one long kernel. Each model below is allowed up to the edge it was measured at, with the
/// largest buffer well under the ~100 ms line and the image byte-identical to the unsplit run. Every
/// other model, larger size, the video models and the upscaler stay off on these cards until measured.
/// Apple Silicon (unified memory) is not affected.
enum ImageGPUGuard {
    /// The failure code a refused run reports; the tabs turn it into `message`.
    static let code = "UNMEASURED_ON_GPU"

    static let message = "Not available on this GPU yet: only SD 1.5 and Z-Image Turbo at 512x512 or smaller have been measured safe on a card without unified memory. Other models, larger sizes, video and upscaling can run one GPU job long enough to restart the Mac, so they stay off until they are measured."

    /// The largest edge measured per model on card 1 of a FirePro D700 (method: sd-cli, the app's arguments,
    /// seed 42, XEON_MTL_CB_STATS=1, largest buffer GPU time):
    /// - SD 1.5 Q8_0, 512x512, 4 steps: 47.4 ms (99.9 ms unsplit), md5 df6588b5e823 both ways, sampling 17.66 s.
    /// - Z-Image Turbo Q4_0, 512x512, 8 steps: 52.4 ms; md5 434f8d17389b with four different slicings. No
    ///   unsplit reference: unsplit, its linear layers and attention each exceed the line.
    static let measuredEdges: [String: Int] = [ImageGenCatalog.sd15.name: 512,
                                                ImageGenCatalog.zImageTurbo.name: 512]

    /// True when the picked card (or the system default for -1) has no unified memory.
    static func isDiscrete(gpuIndex: Int) -> Bool {
        let devices = MTLCopyAllDevices()
        let device = (gpuIndex >= 0 && gpuIndex < devices.count) ? devices[gpuIndex] : MTLCreateSystemDefaultDevice()
        guard let device else { return false }
        return !device.hasUnifiedMemory
    }

    /// Whether an image model is one of the measured ones, at any size.
    static func isMeasuredModel(_ modelName: String) -> Bool {
        measuredEdges[modelName] != nil
    }

    /// Pure rule behind `allowsImage`, separate so tests do not depend on the GPUs present.
    static func allowsImage(modelName: String, width: Int, height: Int, discrete: Bool) -> Bool {
        guard discrete else { return true }
        guard let edge = measuredEdges[modelName] else { return false }
        return width <= edge && height <= edge
    }

    static func allowsImage(modelName: String, width: Int, height: Int, gpuIndex: Int, auxGPUIndex: Int = -1) -> Bool {
        let discrete = isDiscrete(gpuIndex: gpuIndex) || (auxGPUIndex >= 0 && isDiscrete(gpuIndex: auxGPUIndex))
        return allowsImage(modelName: modelName, width: width, height: height, discrete: discrete)
    }

    /// image/0069 on a card without unified memory (ticket 39): one attention over every query and one
    /// large convolution each ran about 95 ms alone in SD 1.5. Split into 1024-query slices, convolutions and
    /// linear layers of at most 4 GMAC, and buffers of at most 4 nodes, the largest SD 1.5 512x512 buffer
    /// measured 47.4 ms on card 1 (99.9 ms before), with byte-identical images.
    static let splitEnvironment = ["XEON_SD_FA_QCHUNK": "1024", "XEON_SD_CONV_MAX_GMAC": "4",
                                   "XEON_SD_LINEAR_MAX_GMAC": "4", "XEON_MTL_MAX_NODES_PER_CB": "4"]

    /// Per model, on top of `splitEnvironment`. Z-Image's head-128 attention runs on the tile kernel (the
    /// driver refuses the fast one) at about 160 ms for 1024 queries, so its slices are bounded by cost.
    /// SD 1.5 keeps the fast kernel and does not get it: it cost 3 s of sampling there (20.6 s vs 17.7 s).
    static func splitEnvironment(forModel modelName: String) -> [String: String] {
        var env = splitEnvironment
        if modelName == ImageGenCatalog.zImageTurbo.name { env["XEON_SD_FA_MAX_GMAC"] = "0.25" }
        return env
    }

    /// Adds the model's split environment when any picked card has no unified memory; a value the user set wins.
    static func applySplits(to env: inout [String: String], gpuIndices: [Int], modelName: String = "") {
        guard gpuIndices.contains(where: { isDiscrete(gpuIndex: $0) }) else { return }
        for (key, value) in splitEnvironment(forModel: modelName) where env[key] == nil { env[key] = value }
    }

    /// Video (Wan) and the ESRGAN upscaler are not measured on a discrete card.
    /// What the placement rule needs to know about one Metal device, in MTLCopyAllDevices order.
    struct Card: Equatable {
        let discrete: Bool
        let headless: Bool
    }

    /// v0.3 ticket 27, 0.2.12 gates on a FirePro D700 pair (Z-Image Turbo Q4_0 512, 8 steps, seed 42, the app's
    /// split environment): with everything on the display card the image came out white one night and
    /// differed from the card 1 reference in 52% of its bytes (mean 1.1, max 161) after a reboot. With the
    /// diffusion model on the display card and the text encoder and VAE on the headless card it was
    /// byte-identical to the reference (md5 434f8d17389b), and so was the reverse. So a Z-Image run on a
    /// display card moves its encoder and VAE to a headless card when there is one and the user chose none.
    /// Returns the diffusion and encoder/VAE indices to run with; -1 keeps a slot as it was.
    static func placement(modelName: String, gpuIndex: Int, auxGPUIndex: Int,
                          cards: [Card], defaultIndex: Int?) -> (gpu: Int, aux: Int) {
        let unchanged = (gpu: gpuIndex, aux: auxGPUIndex)
        guard modelName == ImageGenCatalog.zImageTurbo.name, auxGPUIndex < 0 else { return unchanged }
        guard let gpu = gpuIndex >= 0 ? gpuIndex : defaultIndex, gpu < cards.count,
              cards[gpu].discrete, !cards[gpu].headless else { return unchanged }
        guard let aux = cards.indices.first(where: { $0 != gpu && cards[$0].discrete && cards[$0].headless }) else {
            return unchanged
        }
        return (gpu: gpu, aux: aux)
    }

    /// `placement` for the devices in this Mac.
    static func placement(modelName: String, gpuIndex: Int, auxGPUIndex: Int) -> (gpu: Int, aux: Int) {
        let devices = MTLCopyAllDevices()
        let cards = devices.map { Card(discrete: !$0.hasUnifiedMemory, headless: $0.isHeadless) }
        let systemDefault = MTLCreateSystemDefaultDevice()
        let defaultIndex = devices.firstIndex { $0.registryID == systemDefault?.registryID }
        return placement(modelName: modelName, gpuIndex: gpuIndex, auxGPUIndex: auxGPUIndex,
                         cards: cards, defaultIndex: defaultIndex)
    }

    static func allowsVideo(gpuIndex: Int) -> Bool { !isDiscrete(gpuIndex: gpuIndex) }
    static func allowsUpscale(gpuIndex: Int) -> Bool { !isDiscrete(gpuIndex: gpuIndex) }
}
