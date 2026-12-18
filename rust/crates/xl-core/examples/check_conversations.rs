// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! Reads a 0.2 conversations.json (read-only) and checks decode → encode → decode is stable and nothing is lost.
//! Prints counts only, never conversation text.

use serde_json::Value;
use xl_core::conversations as cv;

fn main() {
    let path = std::env::args().nth(1).expect("usage: check_conversations <conversations.json>");
    let bytes = std::fs::read(&path).expect("readable");
    let original: Value = serde_json::from_slice(&bytes).expect("JSON");
    let list = cv::decode_store(&bytes).expect("decodes");
    let encoded = cv::encode_store(&list);
    let again = cv::decode_store(&encoded).expect("re-decodes");
    let reencoded: Value = serde_json::from_slice(&encoded).unwrap();
    let messages: usize = list.iter().map(|c| c.messages.len()).sum();
    let branches: usize = list.iter().map(|c| c.branches.as_ref().map_or(0, Vec::len)).sum();
    println!("conversations {} · messages {} · branches {}", list.len(), messages, branches);
    println!("stable: {}", again == list);
    println!("nothing lost: {}", reencoded == original);
}
