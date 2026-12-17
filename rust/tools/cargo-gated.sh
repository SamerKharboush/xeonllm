#!/bin/bash
# Runs cargo only while no GPU job (gpu-run.sh) is active, so builds never overlap a D700 run.
# Usage: tools/cargo-gated.sh <cargo args...>
set -u
cd "$(dirname "$0")/.."
while [ "$(ps -axo command= | /usr/bin/grep -c '[g]pu-run.sh')" != "0" ]; do sleep 15; done
exec nice -n 10 cargo "$@" -j 2
