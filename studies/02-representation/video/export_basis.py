"""Writes fr-basis.npz: what learn.py needs to fold a new word into Q-LM FR's embeddings without FR's training
sentences. From experiments/e7/foldin.py (FR's own recipe on its 100,000 TinyStories training sentences):
B = Vt / sqrt(S) (64 x 4*(V+2), float32), pc (context distribution, smoothed), tot (total count), the vocabulary,
and the common words (alphabetic, seen at least 100 times), as E7 and the browser game use.

    python3 export_basis.py      (needs the training sentences, as experiments/e7 does)
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "e7"))
import foldin as F  # noqa: E402

freq = np.zeros(F.V)
for line in open(f"{F.D}/train.txt").readlines()[:F.N]:
    for w in line.split():
        freq[F.wid[w]] += 1
common = np.array([i for i, w in enumerate(F.vocab) if w.isalpha() and freq[i] >= 100], dtype=np.int32)
np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fr-basis.npz"),
                    B=(F.Vt / np.sqrt(F.S)[:, None]).astype(np.float32), pc=F.pc.astype(np.float32), tot=np.float64(F.tot),
                    vocab=np.array(F.vocab), common=common)
print("common words", len(common))
