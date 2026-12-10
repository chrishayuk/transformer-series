#!/bin/sh
# Study 02 reproducibility tests.
set -e
cd "$(dirname "$0")/.."
python3 -I tests/test_embeddings.py
node tests/verify.mjs
python3 -I video/embeddings_by_hand.py | diff - video/embeddings_by_hand.expected.txt && echo "ok   video/embeddings_by_hand.py prints what the script pins"
# The episode's Q-LM shots: learn.py reads fr-basis.npz, so these run from a clone (qlm-engine and FR installed)
(cd video && python3 hook.py 2>/dev/null | diff - hook.expected.txt) && echo "ok   video/hook.py: flew, looking, looking, looking, running"
(cd video && { python3 change.py; sed "s/story-a/story-b/" change.py | python3 -; } 2>/dev/null | diff - change.expected.txt) && echo "ok   video/change.py: story-a gives crying, story-b gives eating"
(cd video && python3 two.py 2>/dev/null | diff - two.expected.txt) && echo "ok   video/two.py: running and forest's sentences together blend"
# fr-basis.npz against E7's fold-in (needs FR's training sentences locally)
if [ -f "$HOME/chris-source/esoteric/q-lm/data/ts/train.txt" ]; then
  (cd video && python3 - <<'PY' 2>/dev/null
import sys, numpy as np
sys.path.insert(0, "../experiments/e7")
import foldin as F, learn as L
lines = [l for l in open(f"{F.D}/train.txt").readlines()[F.N:F.N + 20000] if " dog " in l][:30]
worst = max(float(np.abs(F.vector([s.replace(" dog ", " wug ").split() for s in lines[:k]], "wug")[0]
                         - L.learn([s.replace(" dog ", " wug ") for s in lines[:k]])).max()) for k in (1, 3, 10, 30))
assert worst < 1e-6, worst
print(f"ok   video/learn.py matches experiments/e7/foldin.py (max |diff| {worst:.1e})")
PY
  )
fi
