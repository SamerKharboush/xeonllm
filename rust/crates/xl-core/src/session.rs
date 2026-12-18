// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! The engine session as a pure state machine: events in, effects out, time passed in. The GUI maps its messages
//! to events and the effects to work (xl-engine does the spawning and polling), so every transition is tested
//! here without a window or an engine.

use std::time::{Duration, Instant};

/// What a launch asks for. `payload` is what the driver needs to spawn (an xl-engine launch spec in the app).
#[derive(Debug, Clone, PartialEq)]
pub struct LaunchRequest<S> {
    pub port: u16,
    /// Whether an engine binary was found.
    pub has_engine: bool,
    /// Whether the fit verdict allows the placement (`models::Verdict::Unsafe` and `TooBig` do not).
    pub fit_allowed: bool,
    pub payload: S,
}

#[derive(Debug, Clone, PartialEq)]
pub enum State {
    Idle,
    Launching { since: Instant, pid: Option<u32> },
    Ready { pid: u32 },
    Failed { reason: String },
    Stopping { pid: Option<u32> },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event<S> {
    LaunchRequested(LaunchRequest<S>),
    Spawned(u32),
    SpawnFailed(String),
    HealthOk,
    HealthFailed,
    Exited(Option<i32>),
    StopRequested,
    Stopped,
    Tick,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Effect<S> {
    Spawn(S),
    PollHealth,
    Kill(u32),
    Status(String),
}

pub struct Session {
    pub state: State,
    /// Longest a launch may take before it is called failed (a 35B on the host loads for minutes).
    pub launch_timeout: Duration,
}

impl Default for Session {
    fn default() -> Self {
        Session { state: State::Idle, launch_timeout: Duration::from_secs(600) }
    }
}

/// The user's own llama-server listens there; the app never launches on it.
pub const RESERVED_PORT: u16 = 8080;

impl Session {
    pub fn status(&self) -> String {
        match &self.state {
            State::Idle => "Stopped".into(),
            State::Launching { .. } => "Loading the model…".into(),
            State::Ready { .. } => "Ready".into(),
            State::Failed { reason } => format!("Failed: {reason}"),
            State::Stopping { .. } => "Stopping…".into(),
        }
    }

    fn fail<S>(&mut self, reason: impl Into<String>) -> Vec<Effect<S>> {
        self.state = State::Failed { reason: reason.into() };
        vec![Effect::Status(self.status())]
    }

    pub fn update<S>(&mut self, event: Event<S>, now: Instant) -> Vec<Effect<S>> {
        use Event as E;
        match (&self.state, event) {
            (State::Idle | State::Failed { .. }, E::LaunchRequested(r)) => {
                if r.port == RESERVED_PORT {
                    return self.fail("port 8080 belongs to another server");
                }
                if !r.has_engine {
                    return self.fail("No engine found");
                }
                if !r.fit_allowed {
                    return self.fail("this model does not fit the cards safely");
                }
                self.state = State::Launching { since: now, pid: None };
                vec![Effect::Spawn(r.payload), Effect::Status(self.status())]
            }
            (State::Launching { since, pid: None }, E::Spawned(pid)) => {
                self.state = State::Launching { since: *since, pid: Some(pid) };
                vec![Effect::PollHealth]
            }
            (State::Launching { .. }, E::SpawnFailed(why)) => self.fail(why),
            (State::Launching { pid: Some(pid), .. }, E::HealthOk) => {
                self.state = State::Ready { pid: *pid };
                vec![Effect::Status(self.status())]
            }
            (State::Launching { since, pid }, E::HealthFailed | E::Tick) => {
                if now.duration_since(*since) > self.launch_timeout {
                    let kill = pid.map(Effect::Kill);
                    let mut fx = self.fail("the engine did not become ready in time");
                    fx.splice(0..0, kill);
                    fx
                } else if pid.is_some() {
                    vec![Effect::PollHealth]
                } else {
                    vec![]
                }
            }
            (State::Launching { .. } | State::Ready { .. }, E::Exited(code)) => {
                self.fail(match code {
                    Some(c) => format!("the engine exited ({c})"),
                    None => "the engine was killed".into(),
                })
            }
            (State::Launching { pid, .. }, E::StopRequested) => {
                let pid = *pid;
                self.state = State::Stopping { pid };
                // with nothing spawned yet, the spawn that lands later is killed on arrival
                let mut fx: Vec<Effect<S>> = pid.map(Effect::Kill).into_iter().collect();
                fx.push(Effect::Status(self.status()));
                fx
            }
            (State::Ready { pid }, E::StopRequested) => {
                let pid = *pid;
                self.state = State::Stopping { pid: Some(pid) };
                vec![Effect::Kill(pid), Effect::Status(self.status())]
            }
            (State::Stopping { pid: None }, E::Spawned(pid)) => {
                self.state = State::Stopping { pid: Some(pid) };
                vec![Effect::Kill(pid)]
            }
            (State::Stopping { .. }, E::Stopped | E::Exited(_) | E::SpawnFailed(_)) => {
                self.state = State::Idle;
                vec![Effect::Status(self.status())]
            }
            // a second launch while one runs, a stop while idle, late health answers: nothing to do
            _ => vec![],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(port: u16, engine: bool, fit: bool) -> Event<&'static str> {
        Event::LaunchRequested(LaunchRequest { port, has_engine: engine, fit_allowed: fit, payload: "spec" })
    }

    fn spawns(fx: &[Effect<&str>]) -> bool {
        fx.iter().any(|e| matches!(e, Effect::Spawn(_)))
    }

    #[test]
    fn happy_path() {
        let t = Instant::now();
        let mut s = Session::default();
        assert!(spawns(&s.update(req(8081, true, true), t)));
        assert_eq!(s.update::<&str>(Event::Spawned(42), t), vec![Effect::PollHealth]);
        assert_eq!(s.update::<&str>(Event::HealthFailed, t), vec![Effect::PollHealth]);
        s.update::<&str>(Event::HealthOk, t);
        assert_eq!(s.state, State::Ready { pid: 42 });
        assert_eq!(s.update::<&str>(Event::StopRequested, t)[0], Effect::Kill(42));
        s.update::<&str>(Event::Stopped, t);
        assert_eq!(s.state, State::Idle);
    }

    #[test]
    fn refusals_never_spawn() {
        let t = Instant::now();
        for (port, engine, fit, why) in [(8080, true, true, "8080"), (8081, false, true, "No engine"), (8081, true, false, "fit")] {
            let mut s = Session::default();
            let fx = s.update(req(port, engine, fit), t);
            assert!(!spawns(&fx));
            assert!(matches!(&s.state, State::Failed { reason } if reason.contains(why)), "{:?}", s.state);
        }
    }

    #[test]
    fn launch_times_out_on_tick() {
        let t = Instant::now();
        let mut s = Session { launch_timeout: Duration::from_secs(5), ..Default::default() };
        s.update(req(8081, true, true), t);
        s.update::<&str>(Event::Spawned(7), t);
        assert_eq!(s.update::<&str>(Event::Tick, t + Duration::from_secs(1)), vec![Effect::PollHealth]);
        let fx = s.update::<&str>(Event::Tick, t + Duration::from_secs(6));
        assert_eq!(fx[0], Effect::Kill(7));
        assert!(matches!(s.state, State::Failed { .. }));
    }

    #[test]
    fn exits_fail_the_session() {
        let t = Instant::now();
        let mut s = Session::default();
        s.update(req(8081, true, true), t);
        s.update::<&str>(Event::Spawned(1), t);
        s.update::<&str>(Event::Exited(Some(3)), t);
        assert!(matches!(&s.state, State::Failed { reason } if reason.contains("(3)")));
        // retry from Failed
        assert!(spawns(&s.update(req(8081, true, true), t)));
        s.update::<&str>(Event::Spawned(2), t);
        s.update::<&str>(Event::HealthOk, t);
        s.update::<&str>(Event::Exited(None), t);
        assert!(matches!(&s.state, State::Failed { reason } if reason.contains("killed")));
    }

    #[test]
    fn stop_during_launch_and_ignored_events() {
        let t = Instant::now();
        let mut s = Session::default();
        assert!(s.update::<&str>(Event::StopRequested, t).is_empty());
        assert_eq!(s.state, State::Idle);
        s.update(req(8081, true, true), t);
        assert!(s.update(req(8081, true, true), t).is_empty(), "a second launch is ignored");
        s.update::<&str>(Event::StopRequested, t);
        assert_eq!(s.state, State::Stopping { pid: None });
        // the spawn that lands after the stop is killed
        assert_eq!(s.update::<&str>(Event::Spawned(9), t), vec![Effect::Kill(9)]);
        s.update::<&str>(Event::Exited(Some(-9)), t);
        assert_eq!(s.state, State::Idle);
    }
}
