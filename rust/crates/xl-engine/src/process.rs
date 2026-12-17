// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! The engine process: launched in its own process group, watched through `/health`, its output kept as a tail,
//! and stopped with SIGTERM then SIGKILL to the whole group when the handle drops. Every engine the app starts is
//! written to a pidfile, so the next launch can reap one a crash left holding VRAM, and only after checking that
//! the pid still runs our binary. Nothing here ever finds an engine by name: the user's own llama-server
//! (a launchd agent on 8080) is never touched.

use crate::http::{self, Request, Timeouts};
use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufReader, Read};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

/// A port the app must never take: the user's own llama-server listens there.
pub const RESERVED_PORTS: [u16; 1] = [8080];

#[derive(Debug, Clone)]
pub struct LaunchSpec {
    pub binary: PathBuf,
    pub args: Vec<String>,
    /// The complete environment the engine gets (the caller merges the inherited one in).
    pub env: BTreeMap<String, String>,
    pub port: u16,
    pub working_dir: Option<PathBuf>,
    /// Pidfile shared by every engine the app starts.
    pub pidfile: Option<PathBuf>,
    /// Lines of output kept for diagnosis.
    pub tail_lines: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Health {
    /// Up and answering.
    Ready,
    /// Answering 503 while the model loads.
    Loading,
    /// Nothing answering yet.
    Down,
}

pub type LineSink = Arc<dyn Fn(&str) + Send + Sync>;

pub struct Engine {
    child: Child,
    pub port: u16,
    pgid: i32,
    tail: Arc<Mutex<VecDeque<String>>>,
    pidfile: Option<PathBuf>,
    binary: PathBuf,
}

#[derive(Debug)]
pub enum LaunchError {
    ReservedPort(u16),
    PortInUse(u16),
    Spawn(std::io::Error),
}

impl std::fmt::Display for LaunchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LaunchError::ReservedPort(p) => write!(f, "port {p} belongs to another server"),
            LaunchError::PortInUse(p) => write!(f, "port {p} is already in use"),
            LaunchError::Spawn(e) => write!(f, "the engine could not start: {e}"),
        }
    }
}

impl std::error::Error for LaunchError {}

/// Whether nothing listens on `127.0.0.1:port`.
pub fn port_is_free(port: u16) -> bool {
    std::net::TcpListener::bind(("127.0.0.1", port)).is_ok()
}

/// The first free port from `start`, skipping the reserved ones.
pub fn free_port(start: u16) -> Option<u16> {
    (start..=u16::MAX).find(|p| !RESERVED_PORTS.contains(p) && port_is_free(*p))
}

impl Engine {
    pub fn launch(spec: &LaunchSpec, sink: Option<LineSink>) -> Result<Engine, LaunchError> {
        if RESERVED_PORTS.contains(&spec.port) {
            return Err(LaunchError::ReservedPort(spec.port));
        }
        if !port_is_free(spec.port) {
            return Err(LaunchError::PortInUse(spec.port));
        }
        let mut cmd = Command::new(&spec.binary);
        cmd.args(&spec.args).env_clear().envs(&spec.env).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).process_group(0);
        if let Some(dir) = &spec.working_dir {
            cmd.current_dir(dir);
        }
        let mut child = cmd.spawn().map_err(LaunchError::Spawn)?;
        let pgid = child.id() as i32;
        let tail = Arc::new(Mutex::new(VecDeque::with_capacity(spec.tail_lines)));
        for stream in [child.stdout.take().map(|s| Box::new(s) as Box<dyn Read + Send>), child.stderr.take().map(|s| Box::new(s) as Box<dyn Read + Send>)]
            .into_iter()
            .flatten()
        {
            let tail = tail.clone();
            let sink = sink.clone();
            let keep = spec.tail_lines.max(1);
            thread::spawn(move || {
                for line in BufReader::new(stream).split(b'\n').map_while(Result::ok) {
                    let line = String::from_utf8_lossy(&line).trim_end_matches('\r').to_owned();
                    if let Some(s) = &sink {
                        s(&line);
                    }
                    let mut t = tail.lock().unwrap();
                    if t.len() == keep {
                        t.pop_front();
                    }
                    t.push_back(line);
                }
            });
        }
        if let Some(pf) = &spec.pidfile {
            pidfile::add(pf, child.id() as i32, &spec.binary);
        }
        Ok(Engine { child, port: spec.port, pgid, tail, pidfile: spec.pidfile.clone(), binary: spec.binary.clone() })
    }

    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Exit status once the engine has ended.
    pub fn exited(&mut self) -> Option<std::process::ExitStatus> {
        self.child.try_wait().ok().flatten()
    }

    pub fn tail(&self) -> Vec<String> {
        self.tail.lock().unwrap().iter().cloned().collect()
    }

    pub fn health(&self) -> Health {
        health(self.port)
    }

    /// Waits until `/health` answers 200, the engine exits, or `timeout` passes.
    pub fn wait_ready(&mut self, timeout: Duration) -> Result<(), String> {
        let start = Instant::now();
        loop {
            if let Some(status) = self.exited() {
                return Err(format!("the engine exited ({status}) before it was ready"));
            }
            if self.health() == Health::Ready {
                return Ok(());
            }
            if start.elapsed() > timeout {
                return Err("the engine did not become ready in time".into());
            }
            thread::sleep(Duration::from_millis(250));
        }
    }

    /// SIGTERM to the group, then SIGKILL after `grace`.
    pub fn stop(&mut self, grace: Duration) {
        if self.exited().is_none() {
            signal_group(self.pgid, libc::SIGTERM);
            let start = Instant::now();
            while self.exited().is_none() && start.elapsed() < grace {
                thread::sleep(Duration::from_millis(50));
            }
            if self.exited().is_none() {
                signal_group(self.pgid, libc::SIGKILL);
                let _ = self.child.wait();
            }
        }
        // children left in the group (a helper the engine spawned) go too
        signal_group(self.pgid, libc::SIGKILL);
        if let Some(pf) = &self.pidfile {
            pidfile::remove(pf, self.pgid);
        }
    }

    pub fn binary(&self) -> &Path {
        &self.binary
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.stop(Duration::from_secs(5));
    }
}

fn signal_group(pgid: i32, sig: i32) {
    if pgid > 1 {
        // SAFETY: kill(2) with a negative pid signals one process group, the one this handle created.
        unsafe {
            libc::kill(-pgid, sig);
        }
    }
}

pub fn health(port: u16) -> Health {
    let t = Timeouts { connect: Duration::from_millis(500), read: Duration::from_secs(2) };
    match http::send(port, &Request::get("/health"), t) {
        Ok(r) if r.status == 200 => Health::Ready,
        Ok(r) if r.status == 503 => Health::Loading,
        Ok(_) => Health::Loading,
        Err(_) => Health::Down,
    }
}

pub mod pidfile {
    //! `pid<TAB>binary` per line, for every engine the app started and has not stopped.
    use std::path::Path;

    fn read(path: &Path) -> Vec<(i32, String)> {
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| {
                let (p, b) = l.split_once('\t')?;
                Some((p.trim().parse().ok()?, b.to_owned()))
            })
            .collect()
    }

    fn write(path: &Path, rows: &[(i32, String)]) {
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let text: String = rows.iter().map(|(p, b)| format!("{p}\t{b}\n")).collect();
        let _ = std::fs::write(path, text);
    }

    pub fn add(path: &Path, pid: i32, binary: &Path) {
        let mut rows = read(path);
        rows.retain(|r| r.0 != pid);
        rows.push((pid, binary.display().to_string()));
        write(path, &rows);
    }

    pub fn remove(path: &Path, pid: i32) {
        let mut rows = read(path);
        rows.retain(|r| r.0 != pid);
        write(path, &rows);
    }

    /// The command line of a running pid, or None when it is gone.
    fn command_of(pid: i32) -> Option<String> {
        let out = std::process::Command::new("/bin/ps").args(["-o", "command=", "-p", &pid.to_string()]).output().ok()?;
        let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        (!s.is_empty()).then_some(s)
    }

    /// Stops engines a previous run left behind, each only if its pid still runs the binary it was started from.
    /// Returns the pids stopped.
    pub fn reap_orphans(path: &Path) -> Vec<i32> {
        let mut stopped = vec![];
        for (pid, binary) in read(path) {
            if pid <= 1 {
                continue;
            }
            if command_of(pid).is_some_and(|c| c.starts_with(&binary)) {
                // SAFETY: signals one pid that was recorded by this app and verified to run the recorded binary.
                unsafe {
                    libc::kill(-pid, libc::SIGKILL);
                    libc::kill(pid, libc::SIGKILL);
                }
                stopped.push(pid);
            }
        }
        write(path, &[]);
        stopped
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(dir: &Path, script: &str, port: u16) -> LaunchSpec {
        let bin = dir.join("fake-engine.sh");
        std::fs::write(&bin, format!("#!/bin/sh\n{script}\n")).unwrap();
        std::process::Command::new("/bin/chmod").args(["+x", bin.to_str().unwrap()]).status().unwrap();
        LaunchSpec {
            binary: bin,
            args: vec!["--port".into(), port.to_string()],
            env: [("PATH".to_string(), "/usr/bin:/bin".to_string())].into(),
            port,
            working_dir: None,
            pidfile: Some(dir.join("engine.pid")),
            tail_lines: 3,
        }
    }

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("xl-engine-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn refuses_the_users_server_port() {
        let d = tmp("reserved");
        assert!(matches!(Engine::launch(&spec(&d, "exit 0", 8080), None), Err(LaunchError::ReservedPort(8080))));
    }

    #[test]
    fn keeps_a_tail_and_reports_an_early_exit() {
        let d = tmp("exit");
        let port = free_port(18200).unwrap();
        let mut e = Engine::launch(&spec(&d, "for i in 1 2 3 4 5; do echo line$i; done; echo oops >&2; exit 3", port), None).unwrap();
        let err = e.wait_ready(Duration::from_secs(5)).unwrap_err();
        assert!(err.contains("exited"), "{err}");
        thread::sleep(Duration::from_millis(100));
        let tail = e.tail();
        assert_eq!(tail.len(), 3);
        assert!(tail.contains(&"oops".to_string()));
    }

    #[test]
    fn stop_ends_the_whole_group_and_clears_the_pidfile() {
        let d = tmp("stop");
        let port = free_port(18300).unwrap();
        // a child that ignores TERM, and a grandchild in the same group
        let mut e = Engine::launch(&spec(&d, "trap '' TERM; sleep 30 & sleep 30", port), None).unwrap();
        let pid = e.pid() as i32;
        assert!(std::fs::read_to_string(d.join("engine.pid")).unwrap().starts_with(&format!("{pid}\t")));
        e.stop(Duration::from_millis(300));
        assert!(e.exited().is_some());
        assert_eq!(std::fs::read_to_string(d.join("engine.pid")).unwrap(), "");
        // nothing left in the group
        let left = std::process::Command::new("/usr/bin/pgrep").args(["-g", &pid.to_string()]).output().unwrap();
        assert!(String::from_utf8_lossy(&left.stdout).trim().is_empty());
    }

    #[test]
    fn reaps_only_its_own_binary() {
        let d = tmp("reap");
        let pf = d.join("engine.pid");
        let mut mine = Command::new("/bin/sleep").arg("30").process_group(0).spawn().unwrap();
        // a pid recorded with another binary must be left alone
        let mut other = Command::new("/bin/sleep").arg("30").spawn().unwrap();
        pidfile::add(&pf, mine.id() as i32, Path::new("/bin/sleep"));
        pidfile::add(&pf, other.id() as i32, Path::new("/opt/not-this"));
        let stopped = pidfile::reap_orphans(&pf);
        assert_eq!(stopped, vec![mine.id() as i32]);
        assert!(mine.wait().is_ok());
        assert!(other.try_wait().unwrap().is_none());
        other.kill().unwrap();
        let _ = other.wait();
    }
}
