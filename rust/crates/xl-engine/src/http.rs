// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! A small HTTP/1.1 client for the engine on loopback: one request per connection, a body read as it arrives
//! (chunked or sized), and timeouts on connect and on each read. The engine is never behind TLS, so this needs
//! nothing beyond std, which keeps the dependency tree small and free of AVX2 code paths (ticket 13).

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct Request<'a> {
    pub method: &'a str,
    pub path: &'a str,
    pub headers: Vec<(&'a str, String)>,
    pub body: Option<&'a [u8]>,
}

impl<'a> Request<'a> {
    pub fn get(path: &'a str) -> Self {
        Request { method: "GET", path, headers: vec![], body: None }
    }

    pub fn post_json(path: &'a str, body: &'a [u8]) -> Self {
        Request { method: "POST", path, headers: vec![("Content-Type", "application/json".into())], body: Some(body) }
    }

    pub fn delete(path: &'a str) -> Self {
        Request { method: "DELETE", path, headers: vec![], body: None }
    }

    pub fn bearer(mut self, key: Option<&str>) -> Self {
        if let Some(k) = key.filter(|k| !k.is_empty()) {
            self.headers.push(("Authorization", format!("Bearer {k}")));
        }
        self
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Timeouts {
    pub connect: Duration,
    /// Longest wait for any byte; a long prompt can keep the engine silent for minutes, so streams set this high.
    pub read: Duration,
}

impl Default for Timeouts {
    fn default() -> Self {
        Timeouts { connect: Duration::from_secs(3), read: Duration::from_secs(30) }
    }
}

enum Framing {
    Sized(u64),
    Chunked { left: u64, done: bool },
    UntilClose,
}

/// A response whose body is read on demand.
pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    reader: BufReader<TcpStream>,
    framing: Framing,
}

impl Response {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }

    /// The whole body.
    pub fn bytes(mut self) -> io::Result<Vec<u8>> {
        let mut out = vec![];
        self.read_to_end(&mut out)?;
        Ok(out)
    }

    /// Closes the connection now; the engine keeps a keyed stream running, so this does not stop a generation.
    pub fn close(self) {
        let _ = self.reader.get_ref().shutdown(Shutdown::Both);
    }

    /// A handle that can close the connection from another thread, to unblock a reader.
    pub fn interrupter(&self) -> io::Result<TcpStream> {
        self.reader.get_ref().try_clone()
    }
}

impl Read for Response {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match &mut self.framing {
            Framing::Sized(left) => {
                if *left == 0 {
                    return Ok(0);
                }
                let max = buf.len().min(*left as usize);
                let n = self.reader.read(&mut buf[..max])?;
                if n == 0 {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "body ended early"));
                }
                *left -= n as u64;
                Ok(n)
            }
            Framing::UntilClose => self.reader.read(buf),
            Framing::Chunked { left, done } => {
                if *done {
                    return Ok(0);
                }
                if *left == 0 {
                    let mut line = String::new();
                    if self.reader.read_line(&mut line)? == 0 {
                        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "chunk header missing"));
                    }
                    let size = line.trim().split(';').next().unwrap_or("");
                    let size = u64::from_str_radix(size, 16).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad chunk size"))?;
                    if size == 0 {
                        // trailers, then the blank line
                        loop {
                            let mut t = String::new();
                            if self.reader.read_line(&mut t)? == 0 || t.trim().is_empty() {
                                break;
                            }
                        }
                        *done = true;
                        return Ok(0);
                    }
                    *left = size;
                }
                let max = buf.len().min(*left as usize);
                let n = self.reader.read(&mut buf[..max])?;
                if n == 0 {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "chunk ended early"));
                }
                *left -= n as u64;
                if *left == 0 {
                    let mut crlf = String::new();
                    self.reader.read_line(&mut crlf)?;
                }
                Ok(n)
            }
        }
    }
}

/// Sends one request to `127.0.0.1:port` and reads the status line and headers.
pub fn send(port: u16, req: &Request, timeouts: Timeouts) -> io::Result<Response> {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, timeouts.connect)?;
    stream.set_read_timeout(Some(timeouts.read))?;
    stream.set_write_timeout(Some(timeouts.connect.max(Duration::from_secs(10))))?;
    stream.set_nodelay(true)?;
    let mut head = format!("{} {} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nAccept: */*\r\n", req.method, req.path);
    for (k, v) in &req.headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    if let Some(body) = req.body {
        head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes())?;
    if let Some(body) = req.body {
        stream.write_all(body)?;
    }
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    if reader.read_line(&mut status_line)? == 0 {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "no response"));
    }
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad status line"))?;
    let mut headers = vec![];
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_owned(), v.trim().to_owned()));
        }
    }
    let find = |n: &str| headers.iter().find(|(k, _): &&(String, String)| k.eq_ignore_ascii_case(n)).map(|(_, v)| v.clone());
    let framing = if find("Transfer-Encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked")) {
        Framing::Chunked { left: 0, done: false }
    } else if let Some(len) = find("Content-Length").and_then(|v| v.parse().ok()) {
        Framing::Sized(len)
    } else if req.method == "HEAD" || status == 204 || status == 304 {
        Framing::Sized(0)
    } else {
        Framing::UntilClose
    };
    Ok(Response { status, headers, reader, framing })
}

#[cfg(test)]
pub(crate) mod testserver {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    /// Serves canned responses, one per connection, and hands back each request it read.
    pub fn serve(responses: Vec<Vec<u8>>) -> (u16, thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = thread::spawn(move || {
            let mut seen = vec![];
            for response in responses {
                let (mut s, _) = listener.accept().unwrap();
                let mut buf = vec![0u8; 65536];
                let mut req = vec![];
                // read the head and any Content-Length body
                loop {
                    let n = s.read(&mut buf).unwrap();
                    req.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&req).to_string();
                    if let Some(end) = text.find("\r\n\r\n") {
                        let len = text
                            .lines()
                            .find_map(|l| l.strip_prefix("Content-Length: ").and_then(|v| v.trim().parse::<usize>().ok()))
                            .unwrap_or(0);
                        if req.len() >= end + 4 + len {
                            break;
                        }
                    }
                    if n == 0 {
                        break;
                    }
                }
                seen.push(String::from_utf8_lossy(&req).into_owned());
                for piece in response.chunks(7) {
                    let _ = s.write_all(piece);
                    let _ = s.flush();
                }
            }
            seen
        });
        (port, handle)
    }
}

#[cfg(test)]
mod tests {
    use super::testserver::serve;
    use super::*;

    #[test]
    fn sized_and_chunked_bodies() {
        let (port, server) = serve(vec![
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello".to_vec(),
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n4;x=1\r\ndefg\r\n0\r\n\r\n".to_vec(),
            b"HTTP/1.1 503 Service Unavailable\r\n\r\nloading".to_vec(),
        ]);
        let t = Timeouts::default();
        let r = send(port, &Request::get("/health"), t).unwrap();
        assert_eq!((r.status, r.bytes().unwrap()), (200, b"hello".to_vec()));
        let r = send(port, &Request::post_json("/v1/x", b"{}").bearer(Some("k")), t).unwrap();
        assert_eq!(r.bytes().unwrap(), b"abcdefg".to_vec());
        let r = send(port, &Request::get("/health"), t).unwrap();
        assert_eq!((r.status, r.bytes().unwrap()), (503, b"loading".to_vec()));
        let seen = server.join().unwrap();
        assert!(seen[1].starts_with("POST /v1/x HTTP/1.1\r\n"));
        assert!(seen[1].contains("Authorization: Bearer k\r\n"));
        assert!(seen[1].ends_with("\r\n\r\n{}"));
    }

    #[test]
    fn nothing_listening_fails_fast() {
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        assert!(send(port, &Request::get("/health"), Timeouts::default()).is_err());
    }
}
