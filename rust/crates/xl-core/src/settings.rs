// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! The settings store and the settings archive (export/import as JSON).
//!
//! 0.2.x kept settings in the `dev.xeonllm.app` preferences domain. v0.3 keeps them in its own JSON file
//! (see `Store::load`/`save`); on macOS the first launch copies the 0.2.x values in, read-only, so the old
//! domain is never written. The archive format is unchanged, so a 0.2.x export imports into v0.3 and back.
//! Port of `Sources/Settings/SettingsArchive.swift` (0.2.12); golden cases in `tests/golden/settings-archive.jsonl`.

use crate::settings_keys::RESETTABLE_OPTION_KEYS;
use serde_json::{json, Map, Value as Json};
use std::collections::BTreeMap;
use std::path::Path;

/// One stored value, with the types a preferences domain can hold.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Bool(bool),
    Int(i64),
    Double(f64),
    String(String),
    Data(Vec<u8>),
    Array(Vec<Value>),
    Dict(BTreeMap<String, Value>),
}

impl Value {
    /// How 0.2.x printed a stored value (`"\(object)"` on an NSNumber prints a Bool as 1/0).
    pub fn describe(&self) -> String {
        match self {
            Value::Bool(b) => if *b { "1" } else { "0" }.into(),
            Value::Int(i) => i.to_string(),
            Value::Double(d) => format_double(*d),
            Value::String(s) => s.clone(),
            Value::Data(d) => format!("{} bytes", d.len()),
            Value::Array(a) => format!("({})", a.iter().map(Value::describe).collect::<Vec<_>>().join(", ")),
            Value::Dict(d) => format!("{{{}}}", d.iter().map(|(k, v)| format!("{k} = {}", v.describe())).collect::<Vec<_>>().join("; ")),
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            Value::Int(i) => Some(*i != 0),
            Value::Double(d) => Some(*d != 0.0),
            Value::String(s) => match s.to_lowercase().as_str() {
                "1" | "yes" | "true" => Some(true),
                "0" | "no" | "false" => Some(false),
                _ => None,
            },
            _ => None,
        }
    }

    /// `integer(forKey:)`: numbers truncate, numeric strings parse.
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Bool(b) => Some(*b as i64),
            Value::Int(i) => Some(*i),
            Value::Double(d) => Some(*d as i64),
            Value::String(s) => s.trim().parse::<i64>().ok().or_else(|| s.trim().parse::<f64>().ok().map(|d| d as i64)),
            _ => None,
        }
    }

    pub fn as_double(&self) -> Option<f64> {
        match self {
            Value::Bool(b) => Some(*b as i64 as f64),
            Value::Int(i) => Some(*i as f64),
            Value::Double(d) => Some(*d),
            Value::String(s) => s.trim().parse().ok(),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    /// The archive's JSON form: data is tagged `{"$data": base64}`.
    pub fn to_json(&self) -> Json {
        match self {
            Value::Bool(b) => json!(b),
            Value::Int(i) => json!(i),
            Value::Double(d) => json!(d),
            Value::String(s) => json!(s),
            Value::Data(d) => json!({"$data": base64_encode(d)}),
            Value::Array(a) => Json::Array(a.iter().map(Value::to_json).collect()),
            Value::Dict(d) => Json::Object(d.iter().map(|(k, v)| (k.clone(), v.to_json())).collect()),
        }
    }

    /// Back from JSON; None for null. A one-key `{"$data": …}` object that decodes is data again.
    pub fn from_json(j: &Json) -> Option<Value> {
        Some(match j {
            Json::Null => return None,
            Json::Bool(b) => Value::Bool(*b),
            Json::Number(n) => match n.as_i64() {
                Some(i) => Value::Int(i),
                None => Value::Double(n.as_f64()?),
            },
            Json::String(s) => Value::String(s.clone()),
            Json::Array(a) => Value::Array(a.iter().filter_map(Value::from_json).collect()),
            Json::Object(o) => {
                if o.len() == 1 {
                    if let Some(data) = o.get("$data").and_then(Json::as_str).and_then(base64_decode) {
                        return Some(Value::Data(data));
                    }
                }
                Value::Dict(o.iter().filter_map(|(k, v)| Value::from_json(v).map(|v| (k.clone(), v))).collect())
            }
        })
    }
}

fn format_double(d: f64) -> String {
    if d.fract() == 0.0 && d.abs() < 1e15 {
        format!("{}", d as i64)
    } else {
        format!("{d}")
    }
}

/// The app's settings. Absent keys fall back to each caller's default, as with `UserDefaults`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Store {
    values: BTreeMap<String, Value>,
}

impl Store {
    pub fn new() -> Store {
        Store::default()
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.values.get(key)
    }

    pub fn set(&mut self, key: &str, value: Value) {
        self.values.insert(key.to_owned(), value);
    }

    pub fn remove(&mut self, key: &str) {
        self.values.remove(key);
    }

    pub fn bool_or(&self, key: &str, default: bool) -> bool {
        self.get(key).and_then(Value::as_bool).unwrap_or(default)
    }

    pub fn int_or(&self, key: &str, default: i64) -> i64 {
        self.get(key).and_then(Value::as_int).unwrap_or(default)
    }

    pub fn double_or(&self, key: &str, default: f64) -> f64 {
        self.get(key).and_then(Value::as_double).unwrap_or(default)
    }

    pub fn string_or(&self, key: &str, default: &str) -> String {
        self.get(key).and_then(Value::as_str).unwrap_or(default).to_owned()
    }

    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.values.keys()
    }

    /// Clears every tunable option so it reverts to its default; models and chats are untouched.
    pub fn reset_options_to_defaults(&mut self) {
        for key in RESETTABLE_OPTION_KEYS {
            self.values.remove(*key);
        }
    }

    pub fn load(path: &Path) -> std::io::Result<Store> {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Store::new()),
            Err(e) => return Err(e),
        };
        let json: Json = serde_json::from_str(&text).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let mut store = Store::new();
        if let Json::Object(o) = json {
            for (k, v) in &o {
                if let Some(v) = Value::from_json(v) {
                    store.values.insert(k.clone(), v);
                }
            }
        }
        Ok(store)
    }

    /// Written to a temporary file and renamed over the old one, so a crash never leaves half a file.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let json = Json::Object(self.values.iter().map(|(k, v)| (k.clone(), v.to_json())).collect());
        let tmp = path.with_extension("json.tmp");
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&tmp, serde_json::to_vec_pretty(&json).expect("serialisable"))?;
        std::fs::rename(&tmp, path)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArchiveError {
    /// Not a settings archive (no `config` object).
    InvalidFormat,
    /// Not JSON at all.
    Unreadable,
}

impl ArchiveError {
    /// The 0.2.x wording: its own message for a wrong shape, Foundation's for bytes that are not JSON.
    pub fn message(&self) -> &'static str {
        match self {
            ArchiveError::InvalidFormat => "The settings file is not valid.",
            ArchiveError::Unreadable => "The data couldn’t be read because it isn’t in the correct format.",
        }
    }
}

/// The archive object: format, version, export time and the resettable options that are set.
pub fn export_json(store: &Store, exported_at: &str) -> Json {
    let mut config = Map::new();
    for key in RESETTABLE_OPTION_KEYS {
        if let Some(v) = store.get(key) {
            config.insert((*key).to_owned(), v.to_json());
        }
    }
    json!({"format": "xeonllm-settings", "version": 1, "exported_at": exported_at, "config": config})
}

/// Pretty-printed with sorted keys, as 0.2.x wrote it.
pub fn export_data(store: &Store, exported_at: &str) -> Vec<u8> {
    serde_json::to_vec_pretty(&export_json(store, exported_at)).expect("serialisable")
}

/// Applies an archive's resettable options; null removes one. Returns how many were applied.
pub fn import_data(data: &[u8], store: &mut Store) -> Result<usize, ArchiveError> {
    let root: Json = serde_json::from_slice(data).map_err(|_| ArchiveError::Unreadable)?;
    let config = root.as_object().and_then(|r| r.get("config")).and_then(Json::as_object).ok_or(ArchiveError::InvalidFormat)?;
    let mut count = 0;
    for (key, value) in config {
        if !RESETTABLE_OPTION_KEYS.contains(&key.as_str()) {
            continue;
        }
        match Value::from_json(value) {
            None => store.remove(key),
            Some(v) => store.set(key, v),
        }
        count += 1;
    }
    Ok(count)
}

/// `ISO8601DateFormatter` output in UTC for seconds since 1970, e.g. `2026-12-17T08:05:09Z`.
pub fn iso8601(unix_seconds: i64) -> String {
    let days = unix_seconds.div_euclid(86_400);
    let secs = unix_seconds.rem_euclid(86_400);
    // civil-from-days (Howard Hinnant)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", secs / 3600, (secs / 60) % 60, secs % 60)
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(B64[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Strict, like `Data(base64Encoded:)`: padding required, no whitespace.
pub fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    if bytes.len() % 4 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    for (ci, chunk) in bytes.chunks(4).enumerate() {
        let last = ci == bytes.len() / 4 - 1;
        let mut n = 0u32;
        let mut pad = 0;
        for (i, &c) in chunk.iter().enumerate() {
            let v = if c == b'=' && last && i >= 2 {
                pad += 1;
                0
            } else if pad > 0 {
                return None;
            } else {
                B64.iter().position(|&x| x == c)? as u32
            };
            n = n << 6 | v;
        }
        let full = [(n >> 16) as u8, (n >> 8) as u8, n as u8];
        out.extend_from_slice(&full[..3 - pad]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trip() {
        for s in ["", "f", "fo", "foo", "foob", "fooba", "foobar"] {
            assert_eq!(base64_decode(&base64_encode(s.as_bytes())).unwrap(), s.as_bytes());
        }
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        assert!(base64_decode("Zm9").is_none());
    }

    #[test]
    fn iso_dates() {
        assert_eq!(iso8601(0), "1970-01-01T00:00:00Z");
        assert_eq!(iso8601(1_797_465_909), "2026-12-17T00:05:09Z");
    }

    #[test]
    fn data_survives_an_archive() {
        let mut a = Store::new();
        a.set("mcpServers", Value::Data(vec![0, 1, 2, 255]));
        a.set("dev.unknown", Value::Int(1));
        let mut b = Store::new();
        assert_eq!(import_data(&export_data(&a, "t"), &mut b), Ok(1));
        assert_eq!(b.get("mcpServers"), Some(&Value::Data(vec![0, 1, 2, 255])));
        assert_eq!(b.get("dev.unknown"), None);
    }
}
