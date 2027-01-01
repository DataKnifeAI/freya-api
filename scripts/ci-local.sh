#!/usr/bin/env bash
# Match GitHub CI job "cargo build --release": fmt, clippy -D warnings, tests.
# Extra-space often has no cargo — run on the GPU/host clone (device=user).
set -euo pipefail
cd "$(dirname "$0")/.."
echo "== cargo fmt --check =="
cargo fmt --check
echo "== cargo clippy --all-targets -- -D warnings =="
cargo clippy --all-targets -- -D warnings
echo "== cargo test =="
cargo test
echo "ci-local ok"
