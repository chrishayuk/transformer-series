#!/bin/sh
# Build native and WebAssembly, then run the reproducibility tests.
set -e
cd "$(dirname "$0")/.."
(cd rust && cargo build --release --quiet)
node web/build.mjs
node tests/verify.mjs
