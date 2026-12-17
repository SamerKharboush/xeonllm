// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! Pure pieces of the engine launch: load mode, GPU lists, context labels and the Extra arguments field.
//! Port of the static helpers on `ServerSettings` (`Sources/Servers/Server.swift`) and `ShellWords`
//! (`Sources/App/Support.swift`), 0.2.12. Golden cases in `tests/golden/engine-launch.jsonl`.

use std::collections::BTreeMap;

/// `--load-mode` for the two memory switches; None leaves the engine's default (mmap).
pub fn load_mode(no_mmap: bool, mlock: bool) -> Option<&'static str> {
    match (no_mmap, mlock) {
        (true, true) => Some("mlock"),
        (true, false) => Some("none"),
        (false, true) => Some("mmap+mlock"),
        (false, false) => None,
    }
}

/// GPU indices from a comma list; entries that are not integers are dropped.
pub fn gpu_list(csv: Option<&str>) -> Vec<i64> {
    csv.unwrap_or("").split(',').filter(|s| !s.is_empty()).filter_map(|s| crate::subtitles::swift_int(s.trim_matches([' ', '\t']))).collect()
}

/// "4k", "128k", "1M": whole mebi-tokens as M, everything else in kibi-tokens rounded down.
pub fn context_label(tokens: i64) -> String {
    if tokens >= 1_048_576 && tokens % 1_048_576 == 0 {
        format!("{}M", tokens / 1_048_576)
    } else {
        format!("{}k", tokens / 1024)
    }
}

/// Context sizes to offer: powers of two up to the trained context (1M when unknown), plus the trained size itself.
pub fn context_choices(trained: Option<i64>, lowest: i64) -> Vec<i64> {
    let cap = trained.unwrap_or(1_048_576);
    let mut choices: Vec<i64> =
        [4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576].into_iter().filter(|&c| c >= lowest && c <= cap).collect();
    if let Some(t) = trained {
        if t > choices.last().copied().unwrap_or(0) {
            choices.push(t);
        }
    }
    if choices.is_empty() {
        vec![lowest]
    } else {
        choices
    }
}

/// Splits a command line honouring single and double quotes; `""` is an empty argument.
pub fn shell_words(input: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut has_content = false;
    for ch in input.chars() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            } else {
                current.push(ch);
            }
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
            has_content = true;
        } else if ch == ' ' || ch == '\t' {
            if has_content || !current.is_empty() {
                result.push(std::mem::take(&mut current));
                has_content = false;
            }
        } else {
            current.push(ch);
        }
    }
    if has_content || !current.is_empty() {
        result.push(current);
    }
    result
}

/// The Extra arguments field: `NAME=VALUE` with an uppercase name is an environment variable, every other token
/// a CLI argument (so `--override-kv key=str:foo` stays on the command line). The model's own field comes last and wins.
pub fn extra_arg_tokens(shared: &str, per_model: &str) -> (BTreeMap<String, String>, Vec<String>) {
    fn is_env_name(s: &str) -> bool {
        let mut chars = s.chars();
        let Some(first) = chars.next() else { return false };
        (first == '_' || first.is_uppercase()) && s.chars().all(|c| c == '_' || c.is_numeric() || c.is_uppercase())
    }
    let mut env = BTreeMap::new();
    let mut cli = Vec::new();
    for tok in shell_words(&format!("{shared} {per_model}")) {
        match tok.find('=') {
            Some(eq) if eq > 0 && is_env_name(&tok[..eq]) => {
                env.insert(tok[..eq].to_owned(), tok[eq + 1..].to_owned());
            }
            _ => cli.push(tok),
        }
    }
    (env, cli)
}

/// The reserve the user set, or the share the engine's memory plan keeps on its own (8 %, 768 to 1536 MiB).
pub fn effective_vram_reserve_mb(setting: i64, vram_mb: i64) -> i64 {
    if setting > 0 {
        setting
    } else {
        (0.08 * vram_mb as f64).clamp(768.0, 1536.0) as i64
    }
}

/// Stable INI- and URL-safe id for a model file: the router preset's section and the `"model"` clients send.
pub fn router_alias(model_path: &str) -> String {
    let file = model_path.rsplit('/').next().unwrap_or(model_path);
    let base = match file.rfind('.') {
        Some(dot) if dot > 0 => &file[..dot],
        _ => file,
    };
    let mut slug: String = base.to_lowercase().chars().map(|c| if c.is_alphanumeric() || c == '-' { c } else { '-' }).collect();
    while slug.contains("--") {
        slug = slug.replace("--", "-");
    }
    let slug = slug.trim_matches('-');
    if slug.is_empty() {
        "model".into()
    } else {
        slug.into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shell_words_match_0_2() {
        assert_eq!(shell_words("-a 1  -b 2"), ["-a", "1", "-b", "2"]);
        assert_eq!(shell_words(r#"--system "hola mundo" -x"#), ["--system", "hola mundo", "-x"]);
        assert_eq!(shell_words("--name 'San Juan' x"), ["--name", "San Juan", "x"]);
        assert_eq!(shell_words(r#"-p """#), ["-p", ""]);
        assert!(shell_words("   ").is_empty());
    }

    #[test]
    fn extra_args_split_env_from_cli() {
        let (env, cli) = extra_arg_tokens("GGML_X=1 --override-kv key=str:foo", "XEON_Y=2 GGML_X=3");
        assert_eq!(env.get("GGML_X").map(String::as_str), Some("3"));
        assert_eq!(env.get("XEON_Y").map(String::as_str), Some("2"));
        assert_eq!(cli, ["--override-kv", "key=str:foo"]);
    }

    #[test]
    fn aliases() {
        assert_eq!(router_alias("/m/Qwen3.5-9B-Q4_K_M.gguf"), "qwen3-5-9b-q4_k_m".replace('_', "-"));
        assert_eq!(router_alias("/m/.gguf"), "-gguf".trim_matches('-'));
        assert_eq!(context_choices(Some(40960), 4096), [4096, 8192, 16384, 32768, 40960]);
    }
}
