#!/bin/sh
# XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
# Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Dependency rules of the v0.3 workspace (tickets 13 and 15):
#  - only xl-gui depends on iced;
#  - no wgpu anywhere (the renderer is tiny-skia; wgpu stays opt-in until measured);
#  - xl-core and xl-engine stay free of any GUI crate.
set -eu
cd "$(dirname "$0")/.."
fail=0
for crate in xl-core xl-engine; do
    if cargo tree -p "$crate" -e normal --prefix none 2>/dev/null | /usr/bin/grep -Eq '^(iced|winit|wgpu|tiny-skia) '; then
        echo "FAIL: $crate depends on a GUI crate"
        fail=1
    fi
done
if cargo tree --workspace -e normal --prefix none 2>/dev/null | /usr/bin/grep -Eq '^wgpu(-core|-hal)? '; then
    echo "FAIL: wgpu is in the dependency tree"
    fail=1
fi
users=$(cargo tree --workspace -e normal -i iced --prefix none 2>/dev/null | /usr/bin/grep -E '^xl-' | sort -u | cut -d' ' -f1)
if [ -n "$users" ] && [ "$users" != "xl-gui" ]; then
    echo "FAIL: crates other than xl-gui depend on iced: $users"
    fail=1
fi
[ "$fail" = 0 ] && echo "dependency rules hold"
exit "$fail"
