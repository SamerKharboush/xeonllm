// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later
//
// XeonLLM is a fork of ToshLLM by Engelbert Delgado.

//! The v0.3 window: model list, launch and stop, status line. Decisions live in xl-core (`session`, `models`,
//! `server`); this file maps button presses to session events and session effects to background work.

mod launch;

use iced::futures::channel::{mpsc, oneshot};
use iced::widget::{button, checkbox, column, container, horizontal_space, row, scrollable, text, text_input};
use iced::{Element, Length, Task};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use xl_core::app_settings::AppSettings;
use xl_core::chat::{Conversation, Role, Sampling};
use xl_engine::client::{self, Cancel, ChatError, ChatRequest, Outcome};
use xl_engine::stream;
use xl_core::hardware::HardwareInfo;
use xl_core::models::{self, LocalModel, Verdict};
use xl_core::session::{Effect, Event, Session, State};
use xl_engine::process::{self, Engine, Health, LaunchSpec};

/// Runs blocking work on its own thread and resolves when it is done.
fn blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> impl std::future::Future<Output = T> {
    let (tx, rx) = oneshot::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    async move { rx.await.expect("worker thread") }
}

type Slot = Arc<Mutex<Option<Engine>>>;
type Spec = Option<LaunchSpec>;

struct App {
    data_dir: PathBuf,
    settings: AppSettings,
    hw: Option<HardwareInfo>,
    models: Vec<LocalModel>,
    selected: Option<usize>,
    session: Session,
    status: String,
    engine: Slot,
    note: Option<String>,
    chat: Conversation,
    draft: String,
    cancel: Option<Cancel>,
    last_rate: Option<String>,
}

/// How often a streaming answer repaints: deltas in between are merged (tiny-skia repaints on the CPU).
const REPAINT_EVERY: Duration = Duration::from_millis(50);

#[derive(Debug, Clone)]
enum ChatUpdate {
    Delta { visible: String, reasoning: String },
    Done { error: Option<String>, cut: bool, rate: Option<String> },
}

#[derive(Debug, Clone)]
enum Message {
    Detected(HardwareInfo, Vec<LocalModel>),
    Select(usize),
    ToggleSplit(bool),
    Launch,
    Stop,
    Session(SessionEvent),
    Watch(Option<Option<i32>>),
    Draft(String),
    Send,
    StopAnswer,
    Chat(usize, ChatUpdate),
}

/// Session events that carry no launch spec (those are built here, not sent through messages).
#[derive(Debug, Clone)]
enum SessionEvent {
    Spawned(u32),
    SpawnFailed(String),
    Health(bool),
    Exited(Option<i32>),
    Stopped,
}

impl App {
    fn new() -> (App, Task<Message>) {
        let data_dir = xl_core::paths::data_dir();
        let settings = AppSettings::load(&data_dir);
        // an engine a crash left holding VRAM, recorded by this app and still running our binary
        let reaped = process::pidfile::reap_orphans(&launch::pidfile(&data_dir));
        let note = (!reaped.is_empty()).then(|| format!("Stopped {} engine(s) left from a previous run", reaped.len()));
        let dirs = settings.model_dirs.clone();
        let app = App {
            data_dir,
            settings,
            hw: None,
            models: vec![],
            selected: None,
            session: Session::default(),
            status: "Reading this Mac…".into(),
            engine: Arc::new(Mutex::new(None)),
            note,
            chat: Conversation::with_id(&conversation_id()),
            draft: String::new(),
            cancel: None,
            last_rate: None,
        };
        let task = Task::perform(blocking(move || (xl_core::detect::detect(), models::scan(&dirs))), |(hw, m)| Message::Detected(hw, m));
        (app, task)
    }

    fn save(&mut self) {
        if let Err(e) = self.settings.save(&self.data_dir) {
            self.note = Some(format!("Settings not saved: {e}"));
        }
    }

    fn drive(&mut self, event: Event<Spec>) -> Task<Message> {
        let effects = self.session.update(event, Instant::now());
        let tasks: Vec<Task<Message>> = effects.into_iter().map(|e| self.effect(e)).collect();
        if let State::Ready { .. } = self.session.state {
            return Task::batch(tasks.into_iter().chain([self.watch()]));
        }
        Task::batch(tasks)
    }

    fn effect(&mut self, effect: Effect<Spec>) -> Task<Message> {
        match effect {
            Effect::Status(s) => {
                self.status = s;
                Task::none()
            }
            Effect::Spawn(spec) => {
                let slot = self.engine.clone();
                Task::perform(
                    blocking(move || {
                        let spec = spec.ok_or_else(|| "No engine found".to_string())?;
                        let engine = Engine::launch(&spec, None).map_err(|e| e.to_string())?;
                        let pid = engine.pid();
                        *slot.lock().unwrap() = Some(engine);
                        Ok(pid)
                    }),
                    |r: Result<u32, String>| Message::Session(match r {
                        Ok(pid) => SessionEvent::Spawned(pid),
                        Err(e) => SessionEvent::SpawnFailed(e),
                    }),
                )
            }
            Effect::PollHealth => {
                let slot = self.engine.clone();
                Task::perform(
                    blocking(move || {
                        std::thread::sleep(Duration::from_millis(500));
                        let mut guard = slot.lock().unwrap();
                        let Some(engine) = guard.as_mut() else { return SessionEvent::Exited(None) };
                        if let Some(status) = engine.exited() {
                            return SessionEvent::Exited(status.code());
                        }
                        SessionEvent::Health(engine.health() == Health::Ready)
                    }),
                    Message::Session,
                )
            }
            Effect::Kill(_) => {
                let slot = self.engine.clone();
                Task::perform(
                    blocking(move || {
                        if let Some(mut engine) = slot.lock().unwrap().take() {
                            engine.stop(Duration::from_secs(5));
                        }
                    }),
                    |_| Message::Session(SessionEvent::Stopped),
                )
            }
        }
    }

    /// While ready, notices the engine ending on its own.
    fn watch(&self) -> Task<Message> {
        let slot = self.engine.clone();
        Task::perform(
            blocking(move || {
                std::thread::sleep(Duration::from_secs(2));
                slot.lock().unwrap().as_mut().map(|e| e.exited().map(|s| s.code()))
            }),
            // no engine any more, or one that exited: ended; otherwise still running
            |r: Option<Option<Option<i32>>>| Message::Watch(match r {
                None => Some(None),
                Some(None) => None,
                Some(Some(code)) => Some(code),
            }),
        )
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Detected(hw, models) => {
                self.selected = self
                    .settings
                    .selected_model
                    .as_ref()
                    .and_then(|p| models.iter().position(|m| &m.path == p))
                    .or(if models.is_empty() { None } else { Some(0) });
                self.models = models;
                self.hw = Some(hw);
                self.status = self.session.status();
                Task::none()
            }
            Message::Select(i) => {
                self.selected = Some(i);
                self.settings.selected_model = self.models.get(i).map(|m| m.path.clone());
                self.save();
                Task::none()
            }
            Message::ToggleSplit(on) => {
                self.settings.multi_gpu = on;
                self.save();
                Task::none()
            }
            Message::Launch => {
                let (Some(hw), Some(model)) = (self.hw.as_ref(), self.selected.and_then(|i| self.models.get(i))) else {
                    return Task::none();
                };
                let req = launch::request(&self.settings, hw, model, &self.data_dir);
                self.drive(Event::LaunchRequested(req))
            }
            Message::Stop => self.drive(Event::StopRequested),
            Message::Session(e) => self.drive(match e {
                SessionEvent::Spawned(pid) => Event::Spawned(pid),
                SessionEvent::SpawnFailed(why) => Event::SpawnFailed(why),
                SessionEvent::Health(true) => Event::HealthOk,
                SessionEvent::Health(false) => Event::HealthFailed,
                SessionEvent::Exited(code) => Event::Exited(code),
                SessionEvent::Stopped => Event::Stopped,
            }),
            // still running: keep watching; ended: tell the session
            Message::Watch(None) => match self.session.state {
                State::Ready { .. } => self.watch(),
                _ => Task::none(),
            },
            Message::Watch(Some(code)) => self.drive(Event::Exited(code)),
            Message::Draft(t) => {
                self.draft = t;
                Task::none()
            }
            Message::Send => self.send(),
            Message::StopAnswer => {
                if let Some(c) = self.cancel.take() {
                    c.cancel();
                    let (port, identity) = (self.settings.port, stream::stream_identity(&self.chat.id, None));
                    return Task::perform(blocking(move || client::stop_stream(port, &identity, None).ok()), |_| Message::Draft(String::new()))
                        .discard();
                }
                Task::none()
            }
            Message::Chat(answer, ChatUpdate::Delta { visible, reasoning }) => {
                self.chat.update_answer(answer, &visible, &reasoning);
                Task::none()
            }
            Message::Chat(answer, ChatUpdate::Done { error, cut, rate }) => {
                self.chat.finish_answer(answer, error, cut);
                self.cancel = None;
                self.last_rate = rate;
                Task::none()
            }
        }
    }

    fn send(&mut self) -> Task<Message> {
        if !matches!(self.session.state, State::Ready { .. }) {
            return Task::none();
        }
        let Some(answer) = self.chat.ask(&self.draft) else { return Task::none() };
        self.draft.clear();
        let req = ChatRequest {
            port: self.settings.port,
            api_key: None,
            body: self.chat.request(answer, &Sampling::default()),
            identity: Some(stream::stream_identity(&self.chat.id, None)),
            // a long prompt keeps the engine silent while it reads
            idle_timeout: Duration::from_secs(600),
        };
        let cancel = Cancel::new();
        self.cancel = Some(cancel.clone());
        let (tx, rx) = mpsc::unbounded();
        std::thread::spawn(move || {
            let mut last = Instant::now() - REPAINT_EVERY;
            let result = client::stream_chat(&req, &cancel, |_, acc| {
                if last.elapsed() >= REPAINT_EVERY {
                    last = Instant::now();
                    let _ = tx.unbounded_send(ChatUpdate::Delta { visible: acc.visible.clone(), reasoning: acc.reasoning.clone() });
                }
            });
            let done = match result {
                Ok((acc, outcome)) => {
                    let _ = tx.unbounded_send(ChatUpdate::Delta { visible: acc.visible.clone(), reasoning: acc.reasoning.clone() });
                    let rate = acc.timings.as_ref().and_then(|t| t.generation_tokens_per_second()).map(|r| format!("{r:.1} tok/s generation"));
                    ChatUpdate::Done { error: None, cut: outcome == Outcome::Cancelled, rate }
                }
                Err(e) => ChatUpdate::Done {
                    cut: matches!(&e, ChatError::Stream(s) if s.cut),
                    error: Some(e.to_string()),
                    rate: None,
                },
            };
            let _ = tx.unbounded_send(done);
        });
        Task::run(rx, move |u| Message::Chat(answer, u))
    }

    fn view(&self) -> Element<'_, Message> {
        let hw = self.hw.as_ref();
        let machine = hw.map_or("…".to_string(), |h| {
            let cards: Vec<_> = h.gpus.iter().map(|g| format!("{} ({} GB)", g.name, g.vram_gb())).collect();
            format!("{} · {} · {:.0} GB RAM · {}", h.model, h.cpu_short_name(), h.ram_gb, cards.join(", "))
        });
        let busy = !matches!(self.session.state, State::Idle | State::Failed { .. });
        let mut list = column![].spacing(4);
        for (i, m) in self.models.iter().enumerate() {
            let fit = hw.map(|h| models::fit(m, h, self.settings.ctx, launch::devices(&self.settings, h)));
            let verdict = fit.as_ref().map_or(String::new(), |f| {
                let tag = match f.verdict {
                    Verdict::Fits => "fits",
                    Verdict::Partial => "partly on the host",
                    Verdict::Unsafe => "unsafe on these cards",
                    Verdict::TooBig => "too big",
                };
                format!("{tag}: {}", f.summary)
            });
            let label = row![
                text(m.name.display()).width(Length::FillPortion(3)),
                text(format!("{:.1} GB", m.size_gb())).width(Length::Fixed(80.0)),
                text(verdict).width(Length::FillPortion(3)),
            ]
            .spacing(12);
            let chosen = self.selected == Some(i);
            list = list.push(
                button(label)
                    .width(Length::Fill)
                    .style(if chosen { button::primary } else { button::secondary })
                    .on_press_maybe((!busy).then_some(Message::Select(i))),
            );
        }
        let empty = self.models.is_empty() && self.hw.is_some();
        let body: Element<'_, Message> = if empty {
            text(if self.settings.model_dirs.is_empty() {
                "No model folder yet: put GGUF files in ~/models.".to_string()
            } else {
                format!("No GGUF models in {}", self.settings.model_dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", "))
            })
            .into()
        } else {
            scrollable(list).height(Length::Fill).into()
        };
        let can_launch = !busy && self.selected.is_some() && self.hw.is_some();
        let controls = row![
            button("Launch").on_press_maybe(can_launch.then_some(Message::Launch)),
            button("Stop").on_press_maybe(busy.then_some(Message::Stop)),
            checkbox("Split across cards", self.settings.multi_gpu).on_toggle_maybe((!busy).then_some(Message::ToggleSplit)),
            horizontal_space(),
            text(format!("port {} · context {}", self.settings.port, self.settings.ctx)),
        ]
        .spacing(12);
        let status = match &self.note {
            Some(n) => format!("{} — {n}", self.status),
            None => self.status.clone(),
        };
        let ready = matches!(self.session.state, State::Ready { .. });
        let mut content = column![text(machine).size(13)].spacing(12);
        if ready || !self.chat.turns.is_empty() {
            content = content.push(self.chat_view(ready));
        } else {
            content = content.push(body);
        }
        container(content.push(controls).push(text(status).size(13))).padding(16).into()
    }

    fn chat_view(&self, ready: bool) -> Element<'_, Message> {
        let mut log = column![].spacing(10);
        for t in &self.chat.turns {
            let who = match t.role {
                Role::User => "You",
                Role::Assistant => "Model",
                Role::System => "System",
            };
            let mut turn = column![text(who).size(12)].spacing(4);
            if !t.reasoning.is_empty() {
                turn = turn.push(text(format!("Thinking: {}", t.reasoning)).size(12));
            }
            let body = if t.content.is_empty() && t.incomplete && t.error.is_none() { "…".to_string() } else { t.content.clone() };
            turn = turn.push(text(body));
            if let Some(e) = &t.error {
                turn = turn.push(text(e.clone()).size(12));
            } else if t.incomplete && !self.chat.streaming() {
                turn = turn.push(text("Stopped before the end.").size(12));
            }
            log = log.push(turn);
        }
        let streaming = self.chat.streaming();
        let input = text_input("Message", &self.draft)
            .on_input_maybe((ready && !streaming).then_some(Message::Draft))
            .on_submit_maybe((ready && !streaming).then_some(Message::Send));
        let send = if streaming {
            button("Stop").on_press(Message::StopAnswer)
        } else {
            button("Send").on_press_maybe((ready && !self.draft.trim().is_empty()).then_some(Message::Send))
        };
        let rate = self.last_rate.clone().unwrap_or_default();
        column![
            scrollable(log).height(Length::Fill).anchor_bottom(),
            row![input, send].spacing(8),
            text(rate).size(12),
        ]
        .spacing(8)
        .height(Length::Fill)
        .into()
    }
}

impl Drop for App {
    fn drop(&mut self) {
        // the engine handle stops its process group when dropped
        self.engine.lock().unwrap().take();
    }
}

/// A random enough id for this window's conversation (the engine keys its stream by it).
fn conversation_id() -> String {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    format!("{:08X}-{:04X}-{:08X}", t.as_secs() as u32, std::process::id() as u16, t.subsec_nanos())
}

fn main() -> iced::Result {
    iced::application("XeonLLM", App::update, App::view).window_size((920.0, 620.0)).run_with(App::new)
}
