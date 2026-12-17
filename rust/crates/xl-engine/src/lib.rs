// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! The engine as the app sees it: a supervised process, a small HTTP client for loopback, and the chat stream.

pub mod client;
pub mod http;
pub mod process;
pub mod stream;
