#!/bin/sh
# Study 02 reproducibility tests.
set -e
cd "$(dirname "$0")/.."
python3 -I tests/test_embeddings.py
node tests/verify.mjs
python3 -I video/embeddings_by_hand.py | diff - video/embeddings_by_hand.expected.txt && echo "ok   video/embeddings_by_hand.py prints what the script pins"
# The episode's Q-LM shots (need FR's training sentences locally, as experiments/e7 does)
if [ -f "$HOME/chris-source/esoteric/q-lm/data/ts/train.txt" ]; then
  (cd video && python3 hook.py 2>/dev/null | diff - hook.expected.txt) && echo "ok   video/hook.py: flew, looking, looking, looking, running"
  (cd video && { python3 change.py; sed "s/story-a/story-b/" change.py | python3 -; } 2>/dev/null | diff - change.expected.txt) && echo "ok   video/change.py: story-a gives crying, story-b gives eating"
  (cd video && python3 two.py 2>/dev/null | diff - two.expected.txt) && echo "ok   video/two.py: running and forest's sentences together blend"
fi
