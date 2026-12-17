// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! The slice of Foundation's `URL` the app's logic relies on: an absolute `scheme://authority/path?query#fragment`
//! address split into its parts. Anything without `scheme://` is kept as a relative path, as Foundation does.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Url {
    pub scheme: Option<String>,
    pub user: Option<String>,
    pub password: Option<String>,
    pub host: Option<String>,
    pub port: Option<u16>,
    /// Percent-encoded, as written.
    pub path: String,
    pub query: Option<String>,
    pub fragment: Option<String>,
}

impl Url {
    /// `URL(string:)`: nil for an empty string or one with characters a URL cannot hold unescaped.
    pub fn parse(text: &str) -> Option<Url> {
        if text.is_empty() || text.chars().any(|c| c.is_whitespace() || c.is_control() || matches!(c, '<' | '>' | '"' | '{' | '}' | '|' | '\\' | '^' | '`')) {
            return None;
        }
        let (rest, fragment) = split_once(text, '#');
        let (rest, query) = split_once(rest, '?');
        let mut url = Url { scheme: None, user: None, password: None, host: None, port: None, path: String::new(), query, fragment };
        let after_scheme = match rest.find(':') {
            Some(i) if i > 0 && rest[..i].chars().next().unwrap().is_ascii_alphabetic()
                && rest[..i].chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')) =>
            {
                url.scheme = Some(rest[..i].to_owned());
                &rest[i + 1..]
            }
            _ => rest,
        };
        if let Some(auth_and_path) = after_scheme.strip_prefix("//") {
            let end = auth_and_path.find('/').unwrap_or(auth_and_path.len());
            let authority = &auth_and_path[..end];
            url.path = auth_and_path[end..].to_owned();
            let host_port = match authority.rfind('@') {
                Some(at) => {
                    let (u, p) = split_once(&authority[..at], ':');
                    url.user = Some(u.to_owned());
                    url.password = p;
                    &authority[at + 1..]
                }
                None => authority,
            };
            match host_port.rfind(':') {
                Some(c) if !host_port.ends_with(']') => {
                    let port = &host_port[c + 1..];
                    if !port.is_empty() {
                        url.port = Some(port.parse().ok()?);
                    }
                    url.host = Some(host_port[..c].to_owned());
                }
                _ => url.host = Some(host_port.to_owned()),
            }
        } else {
            url.path = after_scheme.to_owned();
        }
        Some(url)
    }

    /// `pathComponents` without the leading "/": the path's segments, percent-decoded, empty ones dropped.
    pub fn path_components(&self) -> Vec<String> {
        self.path.split('/').filter(|s| !s.is_empty()).map(percent_decode).collect()
    }

    pub fn host_lowercased(&self) -> Option<String> {
        self.host.as_ref().map(|h| h.to_lowercase())
    }

    pub fn to_string(&self) -> String {
        let mut s = String::new();
        if let Some(scheme) = &self.scheme {
            s.push_str(scheme);
            s.push(':');
        }
        if let Some(host) = &self.host {
            s.push_str("//");
            if let Some(user) = &self.user {
                s.push_str(user);
                if let Some(p) = &self.password {
                    s.push(':');
                    s.push_str(p);
                }
                s.push('@');
            }
            s.push_str(host);
            if let Some(port) = self.port {
                s.push_str(&format!(":{port}"));
            }
        }
        s.push_str(&self.path);
        if let Some(q) = &self.query {
            s.push('?');
            s.push_str(q);
        }
        if let Some(f) = &self.fragment {
            s.push('#');
            s.push_str(f);
        }
        s
    }
}

fn split_once(s: &str, c: char) -> (&str, Option<String>) {
    match s.find(c) {
        Some(i) => (&s[..i], Some(s[i + c.len_utf8()..].to_owned())),
        None => (s, None),
    }
}

pub fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() && b[i + 1].is_ascii_hexdigit() && b[i + 2].is_ascii_hexdigit() {
            let hex = |c: u8| (c as char).to_digit(16).unwrap() as u8;
            out.push(hex(b[i + 1]) * 16 + hex(b[i + 2]));
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts() {
        let u = Url::parse("https://user:pw@hf-mirror.com:8443/a/b%20c?x=1#f").unwrap();
        assert_eq!(u.scheme.as_deref(), Some("https"));
        assert_eq!(u.host.as_deref(), Some("hf-mirror.com"));
        assert_eq!(u.port, Some(8443));
        assert_eq!(u.path_components(), vec!["a", "b c"]);
        assert_eq!(u.query.as_deref(), Some("x=1"));
        assert_eq!(u.to_string(), "https://user:pw@hf-mirror.com:8443/a/b%20c?x=1#f");
        assert!(Url::parse("not a url").is_none());
        assert_eq!(Url::parse("hf.co/bartowski/x").unwrap().host, None);
    }
}
