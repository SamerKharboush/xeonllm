// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! XeonLLM v0.3 app logic, free of any GUI toolkit.
//!
//! Each module is a port of a 0.2.x Swift source file. A module is done when it replays every case the
//! Swift app recorded for it (`Tests/XeonLLMTests/BehaviourRecorderTests.swift`, kept under
//! `tests/golden/`), byte for byte.

pub mod app_settings;
pub mod bench;
pub mod catalog;
pub mod chat;
pub mod conversations;
pub mod detect;
pub mod gguf;
pub mod gpu_arch;
pub mod hardware;
pub mod hub;
pub mod images;
pub mod launch;
pub mod model_name;
pub mod models;
pub mod paths;
pub mod server;
pub mod session;
pub mod settings;
pub mod settings_keys;
pub mod subtitles;
pub mod url;
