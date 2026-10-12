#!/bin/bash
# Run a command holding the project's GPU lock (one MPS/MLX job at a time on the 32 GB Mac).
cd "$(dirname "$0")/.." || exit 1
until mkdir .gpu.lock 2>/dev/null; do sleep 10; done
trap 'rmdir .gpu.lock' EXIT
"$@"
