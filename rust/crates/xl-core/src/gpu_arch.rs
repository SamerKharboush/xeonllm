// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! The GPU architecture a card name belongs to (`GPUArchitectureClassifier`).

use regex::Regex;
use std::sync::LazyLock;

fn re(p: &str) -> Regex {
    Regex::new(p).expect("pattern")
}

fn number(value: &str, pattern: &Regex) -> Option<i64> {
    pattern.captures(value).and_then(|c| c.get(1)).and_then(|m| m.as_str().parse().ok())
}

macro_rules! pattern {
    ($name:ident, $p:expr) => {
        static $name: LazyLock<Regex> = LazyLock::new(|| re($p));
    };
}

pattern!(APPLE_M, r"\bm[1-9]\b");
pattern!(MI, r"\bmi\s*(\d{2,3})[a-z]*\b");
pattern!(R9000, r"radeon\s+(?:ai\s+pro\s+)?r9\d{3}");
pattern!(MOBILE, r"radeon\s+(\d{3,4})[ms]\b");
pattern!(RX, r"\brx\s*(\d{3,4})\b");
pattern!(WORKSTATION, r"\bw(\d{4})[a-z]*\b");
pattern!(RADEON_PRO, r"radeon\s+pro\s+(\d{3,4})");
pattern!(R579, r"\br[579]\s");
pattern!(RTX_PRO, r"\brtx\s+pro\s+\d{4}");
pattern!(RTX_A, r"\brtx\s+a\d{4}\b");
pattern!(QUADRO_RTX, r"\bquadro\s+rtx\b");
pattern!(RTX, r"\brtx\s*(\d{4})\b");
pattern!(GTX, r"\bgtx\s*(\d{3,4})\b");
pattern!(NV_BLACKWELL, r"\b(?:gb|b)(?:100|200|300)\b");
pattern!(NV_HOPPER, r"\b(?:gh|h)(?:100|200)\b");
pattern!(NV_AMPERE, r"\b(?:a100|a40|a30|a10)\b");
pattern!(NV_ADA, r"\bl(?:4|20|40)\b");
pattern!(NV_TURING, r"\b(?:t4|titan\s+rtx)\b");
pattern!(NV_VOLTA, r"\bv100\b");
pattern!(NV_PASCAL, r"\bp(?:100|40|4)\b");
pattern!(ARC_B, r"\barc(?:\s+pro)?\s+b\d{2,3}\b");
pattern!(ARC_A, r"\barc(?:\s+pro)?\s+a\d{2,3}\b");

pub fn architecture(name: &str) -> Option<&'static str> {
    let v = name.to_lowercase().replace('™', "");
    if v.trim().is_empty() {
        return None;
    }
    apple(&v).or_else(|| amd(&v)).or_else(|| nvidia(&v)).or_else(|| intel(&v))
}

fn apple(v: &str) -> Option<&'static str> {
    if !v.contains("apple") {
        return None;
    }
    if APPLE_M.is_match(v) || v.contains("gpu") {
        return Some("Apple Silicon");
    }
    None
}

fn amd(v: &str) -> Option<&'static str> {
    if !(v.contains("amd") || v.contains("radeon") || v.contains("instinct") || v.contains("firepro")) {
        return None;
    }
    if v.contains("firepro") {
        return Some("GCN / Vega");
    }
    if let Some(i) = number(v, &MI) {
        match i {
            350.. => return Some("CDNA 4"),
            300.. => return Some("CDNA 3"),
            200.. => return Some("CDNA 2"),
            100.. => return Some("CDNA 1"),
            50.. => return Some("GCN / Vega"),
            _ => {}
        }
    }
    if R9000.is_match(v) {
        return Some("RDNA 4");
    }
    if let Some(m) = number(v, &MOBILE) {
        if m >= 8000 {
            return Some("RDNA 3.5");
        }
        if m >= 700 {
            return if m >= 800 { Some("RDNA 3.5") } else { Some("RDNA 3") };
        }
        if m >= 600 {
            return Some("RDNA 2");
        }
    }
    if v.contains("vega") || v.contains("radeon vii") {
        return Some("GCN / Vega");
    }
    if let Some(rx) = number(v, &RX) {
        match rx {
            9000.. => return Some("RDNA 4"),
            7000.. => return Some("RDNA 3"),
            6000.. => return Some("RDNA 2"),
            5000.. => return Some("RDNA 1"),
            400.. => return Some("GCN / Vega"),
            _ => {}
        }
    }
    if let Some(w) = number(v, &WORKSTATION) {
        match w {
            9000.. => return Some("RDNA 4"),
            7000.. => return Some("RDNA 3"),
            6000.. => return Some("RDNA 2"),
            5000.. => return Some("RDNA 1"),
            _ => {}
        }
    }
    if let Some(p) = number(v, &RADEON_PRO) {
        return Some(if p >= 5000 { "RDNA 1" } else { "GCN / Vega" });
    }
    if R579.is_match(v) {
        return Some("GCN / Vega");
    }
    None
}

fn nvidia(v: &str) -> Option<&'static str> {
    if !(v.contains("nvidia") || v.contains("geforce") || v.contains("quadro") || v.contains("tesla")) {
        return None;
    }
    if v.contains("blackwell") || RTX_PRO.is_match(v) {
        return Some("Blackwell");
    }
    if v.contains("ada") {
        return Some("Ada Lovelace");
    }
    if RTX_A.is_match(v) {
        return Some("Ampere");
    }
    if QUADRO_RTX.is_match(v) {
        return Some("Turing");
    }
    if let Some(r) = number(v, &RTX) {
        match r {
            5000..=5999 => return Some("Blackwell"),
            4000..=4999 => return Some("Ada Lovelace"),
            3000..=3999 => return Some("Ampere"),
            2000..=2999 => return Some("Turing"),
            _ => {}
        }
    }
    if let Some(g) = number(v, &GTX) {
        match g {
            1600.. => return Some("Turing"),
            1000.. => return Some("Pascal"),
            900.. => return Some("Maxwell"),
            600.. => return Some("Kepler"),
            _ => {}
        }
    }
    for (p, arch) in [
        (&*NV_BLACKWELL, "Blackwell"),
        (&*NV_HOPPER, "Hopper"),
        (&*NV_AMPERE, "Ampere"),
        (&*NV_ADA, "Ada Lovelace"),
        (&*NV_TURING, "Turing"),
        (&*NV_VOLTA, "Volta"),
        (&*NV_PASCAL, "Pascal"),
    ] {
        if p.is_match(v) {
            return Some(arch);
        }
    }
    None
}

fn intel(v: &str) -> Option<&'static str> {
    if !(v.contains("intel") || v.contains("arc")) {
        return None;
    }
    if ARC_B.is_match(v) {
        return Some("Xe2 / Battlemage");
    }
    if ARC_A.is_match(v) {
        return Some("Xe HPG / Alchemist");
    }
    if v.contains("iris xe") {
        return Some("Xe LP");
    }
    None
}

/// A card whose Metal SIMD-group width is 64 (GCN/Vega against RDNA).
pub fn is_simd_width_64(arch: Option<&str>) -> bool {
    arch == Some("GCN / Vega")
}

/// Whether Auto may try a turbo4 KV cache: never on a 64-lane or unknown card (fail closed).
pub fn turbo4_auto_kv_allowed(arch: Option<&str>) -> bool {
    arch.is_some_and(|a| !is_simd_width_64(Some(a)))
}

pub fn turbo4_auto_kv_allowed_all(archs: &[Option<&str>]) -> bool {
    !archs.is_empty() && archs.iter().all(|a| turbo4_auto_kv_allowed(*a))
}

#[cfg(test)]
mod tests {
    use super::architecture as a;

    #[test]
    fn classifies() {
        assert_eq!(a("AMD FirePro D700"), Some("GCN / Vega"));
        assert_eq!(a("AMD Radeon RX 6800 XT"), Some("RDNA 2"));
        assert_eq!(a("AMD Radeon Pro W5700X"), Some("RDNA 1"));
        assert_eq!(a("AMD Radeon Pro 580X"), Some("GCN / Vega"));
        assert_eq!(a("AMD Radeon Pro Vega II"), Some("GCN / Vega"));
        assert_eq!(a("NVIDIA GeForce GTX 1080 Ti"), Some("Pascal"));
        assert_eq!(a("Intel(R) Iris Xe Graphics"), Some("Xe LP"));
        assert_eq!(a("Apple M2 Max"), Some("Apple Silicon"));
        assert_eq!(a("  "), None);
        assert_eq!(a("Intel UHD Graphics 630"), None);
    }
}
