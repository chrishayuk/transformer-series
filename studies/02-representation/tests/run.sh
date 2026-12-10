#!/bin/sh
# Study 02 reproducibility tests.
set -e
cd "$(dirname "$0")/.."
python3 -I tests/test_embeddings.py
node tests/verify.mjs
