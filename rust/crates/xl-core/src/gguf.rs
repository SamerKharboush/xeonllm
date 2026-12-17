// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! GGUF headers: metadata, tensor flags, the expert/lazy weight split and the MTP head scan.
//! Port of `Sources/Models/GGUFMetadata.swift` (0.2.12); golden cases in `tests/golden/gguf-headers.jsonl`.
//! Only the header is read (at most 32 MiB from the start of each file), never the weights.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 4] = b"GGUF";
const HEADER_LIMIT: u64 = 32 * 1024 * 1024;
const TENSOR_COUNT_KEY: &str = "gguf.tensor_count";
/// Who published the file; quantisers often write these after the tokenizer.
const LATE_STRING_KEYS: [&str; 4] = ["general.url", "general.repo_url", "general.source.url", "general.quantized_by"];
const MOE_ARCHITECTURES: [&str; 6] = ["olmoe", "deepseek", "deepseek2", "deepseek2-ocr", "deepseek32", "deepseek4"];

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Metadata {
    strings: BTreeMap<String, String>,
    integers: BTreeMap<String, u64>,
    /// Integer arrays by key (`<arch>.attention.head_count` is per layer in some files).
    integer_arrays: BTreeMap<String, Vec<u64>>,
}

impl Metadata {
    pub fn string(&self, key: &str) -> Option<&str> {
        self.strings.get(key).map(String::as_str)
    }

    /// The value under `suffix` exactly, else the first key (in key order) ending in `.suffix`.
    pub fn uint32(&self, suffix: &str) -> Option<u32> {
        let dotted = format!(".{suffix}");
        let value = self.integers.get(suffix).or_else(|| self.integers.iter().find(|(k, _)| k.ends_with(&dotted)).map(|(_, v)| v))?;
        u32::try_from(*value).ok()
    }

    /// The largest entry of the integer arrays under `suffix`; the widest layer is what a bound has to fit.
    pub fn uint32_max(&self, suffix: &str) -> Option<u32> {
        let dotted = format!(".{suffix}");
        let max = self.integer_arrays.iter().filter(|(k, _)| *k == suffix || k.ends_with(&dotted)).flat_map(|(_, v)| v.iter()).max()?;
        u32::try_from(*max).ok()
    }

    pub fn tensor_count(&self) -> Option<u64> {
        self.integers.get(TENSOR_COUNT_KEY).copied()
    }

    /// Whole layers, against a prediction head packaged alone (it declares the layer count but holds a few tensors).
    pub fn holds_whole_layers(&self) -> bool {
        match (self.tensor_count(), self.uint32("block_count")) {
            (Some(t), Some(b)) if b > 0 => t >= 4 * b as u64,
            _ => false,
        }
    }

    /// Quantisation the header declares; more reliable than `general.name`.
    pub fn file_type_label(&self) -> Option<&'static str> {
        file_type_label(*self.integers.get("general.file_type")?)
    }

    pub fn trained_context(&self) -> Option<i64> {
        let arch = self.string("general.architecture")?;
        let n = self.uint32(&format!("{arch}.context_length"))?;
        (n > 0).then_some(n as i64)
    }

    pub fn is_moe(&self) -> bool {
        if let Some(experts) = self.uint32("expert_count") {
            return experts > 0;
        }
        self.string("general.architecture").is_some_and(|a| MOE_ARCHITECTURES.contains(&a.to_lowercase().as_str()))
    }
}

pub fn file_type_label(value: u64) -> Option<&'static str> {
    Some(match value {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4",
        39 => "NVFP4",
        40 => "Q1_0",
        41 => "Q2_0",
        141 | 142 => "PQ2_0",
        143 => "PTQ1_0",
        _ => return None,
    })
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TensorFlags {
    pub has_next_n_tensor: bool,
    pub has_turbo_quant_tensor: bool,
    /// Metal refuses bf16 on cards without the family that provides it, weights included.
    pub has_bf16_tensor: bool,
    /// Experts whose scales live in a companion tensor; the meta backend cannot split those.
    pub has_expert_scale_tensor: bool,
    /// Bytes of block 0, split between its expert weights and the rest (`--n-cpu-moe` moves only the experts).
    pub expert_bytes_per_layer: u64,
    pub other_bytes_per_layer: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WeightSplit {
    /// The routed expert banks.
    pub expert_bytes: u64,
    /// Tables the engine reads from the file on demand.
    pub lazy_bytes: u64,
}

impl std::ops::Add for WeightSplit {
    type Output = WeightSplit;
    fn add(self, b: WeightSplit) -> WeightSplit {
        WeightSplit { expert_bytes: self.expert_bytes.wrapping_add(b.expert_bytes), lazy_bytes: self.lazy_bytes.wrapping_add(b.lazy_bytes) }
    }
}

/// Average bytes per element by GGUF type id; unknown types count as a four-bit K quant.
fn bytes_per_element(type_id: u32) -> f64 {
    match type_id {
        0 => 4.0,
        1 | 30 => 2.0,
        2 | 3 => 18.0 / 32.0,
        6 | 7 => 22.0 / 32.0,
        8 => 34.0 / 32.0,
        10 => 84.0 / 256.0,
        11 => 110.0 / 256.0,
        12 => 144.0 / 256.0,
        13 => 176.0 / 256.0,
        14 => 210.0 / 256.0,
        20 => 18.0 / 32.0,
        23 => 136.0 / 256.0,
        39 => 17.0 / 32.0,
        142 => 34.0 / 128.0,
        143 => 28.0 / 128.0,
        _ => 144.0 / 256.0,
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    offset: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Cursor { data, offset: 0 }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.offset.checked_add(n)?;
        let bytes = self.data.get(self.offset..end)?;
        self.offset = end;
        Some(bytes)
    }

    fn skip(&mut self, n: usize) -> bool {
        self.take(n).is_some()
    }

    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }

    fn u16(&mut self) -> Option<u16> {
        self.take(2).map(|b| u16::from_le_bytes(b.try_into().unwrap()))
    }

    fn u32(&mut self) -> Option<u32> {
        self.take(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    }

    fn u64(&mut self) -> Option<u64> {
        self.take(8).map(|b| u64::from_le_bytes(b.try_into().unwrap()))
    }

    fn string(&mut self, max_len: u64) -> Option<String> {
        let len = self.u64()?;
        if len > max_len {
            return None;
        }
        String::from_utf8(self.take(usize::try_from(len).ok()?)?.to_vec()).ok()
    }

    fn skip_string(&mut self, max_len: u64) -> bool {
        match self.u64() {
            Some(len) if len <= max_len => usize::try_from(len).is_ok_and(|n| self.skip(n)),
            _ => false,
        }
    }

    fn primitive_size(t: u32) -> Option<usize> {
        match t {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4..=6 => Some(4),
            10..=12 => Some(8),
            _ => None,
        }
    }

    fn header(&mut self, tensor_limit: Option<u64>) -> Option<(u64, u64)> {
        if self.take(4)? != MAGIC || self.u32()? < 2 {
            return None;
        }
        let tensors = self.u64()?;
        if tensor_limit.is_some_and(|l| tensors > l) {
            return None;
        }
        let metadata = self.u64()?;
        (metadata <= 1_000_000).then_some((tensors, metadata))
    }

    fn skip_value(&mut self, t: u32) -> bool {
        match t {
            8 => self.skip_string(64 << 20),
            9 => {
                let (Some(et), Some(count)) = (self.u32(), self.u64()) else { return false };
                if et == 9 || count > 100_000_000 {
                    return false;
                }
                if et == 8 {
                    return (0..count).all(|_| self.skip_string(64 << 20));
                }
                match Self::primitive_size(et).and_then(|s| count.checked_mul(s as u64)).and_then(|n| usize::try_from(n).ok()) {
                    Some(n) => self.skip(n),
                    None => false,
                }
            }
            _ => Self::primitive_size(t).is_some_and(|n| self.skip(n)),
        }
    }

    /// An integer array as u64s; other arrays and arrays over 4096 entries are skipped and come back empty.
    fn integer_array(&mut self) -> Option<Vec<u64>> {
        let et = self.u32()?;
        let count = self.u64()?;
        if et == 9 || count > 100_000_000 {
            return None;
        }
        let count = usize::try_from(count).ok()?;
        match et {
            0..=5 | 7 | 10 | 11 => {
                let size = Self::primitive_size(et)?;
                if count > 4096 {
                    return self.skip(count * size).then(Vec::new);
                }
                (0..count)
                    .map(|_| match size {
                        1 => self.u8().map(u64::from),
                        2 => self.u16().map(u64::from),
                        4 => self.u32().map(u64::from),
                        _ => self.u64(),
                    })
                    .collect()
            }
            8 => (0..count).all(|_| self.skip_string(64 << 20)).then(Vec::new),
            _ => {
                let n = (count as u64).checked_mul(Self::primitive_size(et)? as u64)?;
                self.skip(usize::try_from(n).ok()?).then(Vec::new)
            }
        }
    }

    /// The `general.*` values stored after the tokenizer, found by key instead of walking every token.
    fn find_general_values(&self, wanted: &BTreeSet<&str>) -> (Option<u32>, BTreeMap<String, String>) {
        let d = self.data;
        let needle = b"general.";
        let mut file_type = None;
        let mut found = BTreeMap::new();
        let mut start = self.offset;
        let mut end = d.len();
        while start + needle.len() <= end {
            let Some(pos) = find(&d[start..end], needle).map(|p| p + start) else { break };
            start = pos + needle.len();
            if pos < 8 {
                continue;
            }
            let key_len = u64::from_le_bytes(d[pos - 8..pos].try_into().unwrap());
            if key_len > 256 {
                continue;
            }
            let key_end = pos + key_len as usize;
            if key_end + 12 > d.len() {
                continue;
            }
            let Ok(key) = std::str::from_utf8(&d[pos..key_end]) else { continue };
            let t = u32::from_le_bytes(d[key_end..key_end + 4].try_into().unwrap());
            if key == "general.file_type" && t == 4 && file_type.is_none() {
                file_type = Some(u32::from_le_bytes(d[key_end + 4..key_end + 8].try_into().unwrap()));
                end = end.min(key_end + 65_536);
            } else if t == 8 && wanted.contains(key) && !found.contains_key(key) {
                let len = u64::from_le_bytes(d[key_end + 4..key_end + 12].try_into().unwrap());
                let vs = key_end + 12;
                if len > 4096 || vs + len as usize > d.len() {
                    continue;
                }
                if let Ok(v) = std::str::from_utf8(&d[vs..vs + len as usize]) {
                    found.insert(key.to_owned(), v.to_owned());
                }
            }
            if file_type.is_some() && found.len() == wanted.len() {
                break;
            }
        }
        (file_type, found)
    }
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Metadata from header bytes; `data` only needs to span the header, so a range request can stand in for the file.
pub fn parse(data: &[u8]) -> Option<Metadata> {
    let mut c = Cursor::new(data);
    let (tensor_count, metadata_count) = c.header(None)?;
    let mut m = Metadata::default();
    m.integers.insert(TENSOR_COUNT_KEY.into(), tensor_count);
    for _ in 0..metadata_count {
        let key = c.string(1 << 20)?;
        let t = c.u32()?;
        // Converters put general.file_type after the tokenizer; read it directly instead of walking every token.
        if key.starts_with("tokenizer.") {
            let wanted: BTreeSet<&str> = LATE_STRING_KEYS.iter().copied().filter(|k| !m.strings.contains_key(*k)).collect();
            let (file_type, strings) = c.find_general_values(&wanted);
            if let Some(ft) = file_type {
                m.integers.insert("general.file_type".into(), ft as u64);
            }
            for (k, v) in strings {
                m.strings.entry(k).or_insert(v);
            }
            return Some(m);
        }
        let signed = |v: i64, m: &mut Metadata| {
            if v >= 0 {
                m.integers.insert(key.clone(), v as u64);
            }
        };
        match t {
            0 => {
                let v = c.u8()?;
                m.integers.insert(key, v as u64);
            }
            1 => signed(c.u8()? as i8 as i64, &mut m),
            2 => {
                let v = c.u16()?;
                m.integers.insert(key, v as u64);
            }
            3 => signed(c.u16()? as i16 as i64, &mut m),
            4 => {
                let v = c.u32()?;
                m.integers.insert(key, v as u64);
            }
            5 => signed(c.u32()? as i32 as i64, &mut m),
            8 => {
                let v = c.string(4 << 20)?;
                m.strings.insert(key, v);
            }
            9 => {
                let v = c.integer_array()?;
                if !v.is_empty() {
                    m.integer_arrays.insert(key, v);
                }
            }
            10 => {
                let v = c.u64()?;
                m.integers.insert(key, v);
            }
            11 => signed(c.u64()? as i64, &mut m),
            _ => {
                if !c.skip_value(t) {
                    return None;
                }
            }
        }
    }
    Some(m)
}

/// One file's expert and lazy bytes from its tensor offsets, or None when `data` ends inside the tensor table.
pub fn weight_split_from(data: &[u8], file_size: u64) -> Option<WeightSplit> {
    let mut c = Cursor::new(data);
    let (tensor_count, metadata_count) = c.header(Some(10_000_000))?;
    let mut alignment = 32u64;
    for _ in 0..metadata_count {
        let key = c.string(1 << 20)?;
        let t = c.u32()?;
        if key == "general.alignment" && t == 4 {
            let v = c.u32()?;
            if v == 0 {
                return None;
            }
            alignment = v as u64;
        } else if !c.skip_value(t) {
            return None;
        }
    }
    let mut tensors = Vec::with_capacity(tensor_count.min(100_000) as usize);
    for _ in 0..tensor_count {
        let name = c.string(1 << 20)?;
        let dims = c.u32()?;
        if dims > 8 || !c.skip(dims as usize * 8) {
            return None;
        }
        c.u32()?;
        let offset = c.u64()?;
        tensors.push((name, offset));
    }
    let data_start = (c.offset as u64).div_ceil(alignment) * alignment;
    if file_size < data_start {
        return None;
    }
    let data_bytes = file_size - data_start;
    tensors.sort_by_key(|t| t.1);
    let mut split = WeightSplit::default();
    for (i, (name, offset)) in tensors.iter().enumerate() {
        let end = tensors.get(i + 1).map_or(data_bytes, |t| t.1);
        if end < *offset {
            return None;
        }
        let bytes = end - offset;
        if name.contains("_exps.") {
            split.expert_bytes = split.expert_bytes.wrapping_add(bytes);
        }
        // the engine's rule (TENSOR_READ_LAZY, auto): the per-layer token table past 4 GiB
        if name == "per_layer_token_embd.weight" && bytes > 4 << 30 {
            split.lazy_bytes = split.lazy_bytes.wrapping_add(bytes);
        }
    }
    Some(split)
}

/// Flags and block-0 byte counts of one file's tensor table; all-false when the header cannot be read.
pub fn tensor_flags_from(data: &[u8]) -> TensorFlags {
    tensor_flags_inner(data).unwrap_or_default()
}

fn tensor_flags_inner(data: &[u8]) -> Option<TensorFlags> {
    let mut c = Cursor::new(data);
    let (tensor_count, metadata_count) = c.header(Some(10_000_000))?;
    for _ in 0..metadata_count {
        c.skip_string(1 << 20).then_some(())?;
        let t = c.u32()?;
        c.skip_value(t).then_some(())?;
    }
    let mut f = TensorFlags::default();
    for _ in 0..tensor_count {
        let name = c.string(1 << 20)?;
        let dims = c.u32()?;
        if dims > 8 {
            return None;
        }
        let mut elements = 1u64;
        for _ in 0..dims {
            elements = elements.wrapping_mul(c.u64()?.max(1));
        }
        let t = c.u32()?;
        c.u64()?;
        if name.starts_with("blk.0.") {
            let bytes = (elements as f64 * bytes_per_element(t)) as u64;
            if name.contains("_exps.") {
                f.expert_bytes_per_layer = f.expert_bytes_per_layer.wrapping_add(bytes);
            } else {
                f.other_bytes_per_layer = f.other_bytes_per_layer.wrapping_add(bytes);
            }
        }
        f.has_next_n_tensor |= name.contains(".nextn.");
        f.has_turbo_quant_tensor |= t == 45 || t == 46;
        f.has_bf16_tensor |= t == 30;
        f.has_expert_scale_tensor |= name.ends_with("_exps.scale");
    }
    Some(f)
}

/// Whether the header names a `blk.*.nextn.*` tensor, by searching for the name instead of decoding every entry.
pub fn scan_for_next_n(data: &[u8]) -> bool {
    let needle = b".nextn.";
    let mut start = 0;
    while start + needle.len() <= data.len() {
        let Some(pos) = find(&data[start..], needle).map(|p| p + start) else { return false };
        start = pos + needle.len();
        let match_end = pos + needle.len();
        for name_start in pos.saturating_sub(256).max(8)..=pos {
            let len = u64::from_le_bytes(data[name_start - 8..name_start].try_into().unwrap());
            if len == 0 || len > 1024 {
                continue;
            }
            let name_end = name_start + len as usize;
            if name_end < match_end || name_end + 4 > data.len() {
                continue;
            }
            let Ok(name) = std::str::from_utf8(&data[name_start..name_end]) else { continue };
            if !name.starts_with("blk.") || !name.contains(".nextn.") {
                continue;
            }
            let dims = u32::from_le_bytes(data[name_end..name_end + 4].try_into().unwrap());
            if dims <= 8 && name_end + 4 + dims as usize * 8 + 12 <= data.len() {
                return true;
            }
        }
    }
    false
}

/// The parts of a split GGUF (`<base>-00001-of-000NN.gguf`) in order, or empty for a single file.
pub fn split_siblings(path: &Path) -> Vec<PathBuf> {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else { return vec![] };
    let Some(stem) = name.strip_suffix(".gguf") else { return vec![] };
    let parts: Vec<&str> = stem.split("-of-").collect();
    if parts.len() != 2 {
        return vec![];
    }
    let Some(total) = crate::subtitles::swift_int(parts[1]).filter(|&t| t > 1) else { return vec![] };
    let Some(dash) = parts[0].rfind('-') else { return vec![] };
    let base = &parts[0][..dash];
    let dir = path.parent().unwrap_or(Path::new(""));
    (1..=total).map(|i| dir.join(format!("{base}-{i:05}-of-{total:05}.gguf"))).collect()
}

/// Up to the first 32 MiB of a file; a symlink is followed to the model it names.
pub fn read_header(path: &Path) -> Option<Vec<u8>> {
    let file = std::fs::File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    if len == 0 {
        return None;
    }
    let mut buf = Vec::with_capacity(len.min(HEADER_LIMIT) as usize);
    file.take(HEADER_LIMIT).read_to_end(&mut buf).ok()?;
    Some(buf)
}

pub fn metadata(path: &Path) -> Option<Metadata> {
    parse(&read_header(path)?)
}

/// Flags merged over every part of a split model (the head is in the last part).
pub fn tensor_flags(path: &Path) -> TensorFlags {
    let siblings = split_siblings(path);
    if siblings.len() <= 1 {
        return read_header(path).map(|d| tensor_flags_from(&d)).unwrap_or_default();
    }
    siblings.iter().filter(|p| p.exists()).filter_map(|p| read_header(p)).map(|d| tensor_flags_from(&d)).fold(TensorFlags::default(), |a, f| TensorFlags {
        has_next_n_tensor: a.has_next_n_tensor || f.has_next_n_tensor,
        has_turbo_quant_tensor: a.has_turbo_quant_tensor || f.has_turbo_quant_tensor,
        has_bf16_tensor: a.has_bf16_tensor || f.has_bf16_tensor,
        has_expert_scale_tensor: a.has_expert_scale_tensor || f.has_expert_scale_tensor,
        expert_bytes_per_layer: a.expert_bytes_per_layer.wrapping_add(f.expert_bytes_per_layer),
        other_bytes_per_layer: a.other_bytes_per_layer.wrapping_add(f.other_bytes_per_layer),
    })
}

pub fn has_next_n_tensor(path: &Path) -> bool {
    let siblings = split_siblings(path);
    let parts = if siblings.len() > 1 { siblings } else { vec![path.to_path_buf()] };
    parts.iter().filter_map(|p| read_header(p)).any(|d| scan_for_next_n(&d))
}

/// The split across every part of a local model, or None when a part's header cannot be read.
pub fn weight_split(path: &Path) -> Option<WeightSplit> {
    let siblings = split_siblings(path);
    let parts = if siblings.len() > 1 { siblings } else { vec![path.to_path_buf()] };
    parts.iter().try_fold(WeightSplit::default(), |total, part| {
        let size = std::fs::metadata(part).ok()?.len();
        Some(total + weight_split_from(&read_header(part)?, size)?)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_names() {
        let p = Path::new("/m/Big-Q4_K_M-00002-of-00003.gguf");
        let s = split_siblings(p);
        assert_eq!(s.len(), 3);
        assert_eq!(s[0], Path::new("/m/Big-Q4_K_M-00001-of-00003.gguf"));
        assert!(split_siblings(Path::new("/m/One.gguf")).is_empty());
    }
}
