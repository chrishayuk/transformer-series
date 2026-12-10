#!/bin/sh
# Study 02 reproducibility tests.
set -e
cd "$(dirname "$0")/.."
python3 -I tests/test_embeddings.py
node tests/verify.mjs
python3 -I video/embeddings_by_hand.py | diff - video/embeddings_by_hand.expected.txt && echo "ok   video/embeddings_by_hand.py prints what the script pins"
