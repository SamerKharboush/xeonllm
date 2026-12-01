// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

import Foundation

enum DflashPolicy {
    /// Auto only drafts on a full-GPU plan. A MoE with host experts (--n-cpu-moe)
    /// verifies against the union of host experts of its tokens, which reads slower.
    static func autoEligible(isMoE: Bool, ncmoe: Int) -> Bool {
        !(isMoE && ncmoe > 0)
    }

    static func shouldWarn(fractions: [Double]) -> Bool {
        fractions.count(where: { $0 >= 0.95 }) >= 3
    }
}
