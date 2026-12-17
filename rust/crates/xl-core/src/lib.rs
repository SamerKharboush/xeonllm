// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! XeonLLM v0.3 app logic, free of any GUI toolkit.
//!
//! Each module is a port of a 0.2.x Swift source file. A module is done when it replays every case the
//! Swift app recorded for it (`Tests/XeonLLMTests/BehaviourRecorderTests.swift`, kept under
//! `tests/golden/`), byte for byte.

pub mod hub;
pub mod model_name;
pub mod subtitles;
pub mod url;
