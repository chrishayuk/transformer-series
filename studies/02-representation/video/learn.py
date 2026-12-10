"""Study 02's two helpers for the episode's opening. learn: a new word's embedding from a few sentences, by FR's own
recipe (count its company, weight it against FR's 100,000 training sentences, squeeze it with FR's fixed projection:
experiments/e7/foldin.py). Nothing is trained and nothing else moves. nearest: the common words (seen at least 100
times in those sentences) whose embeddings point most the same way, as in E7 and the browser game."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "e7"))
import foldin as F  # noqa: E402
import qlm  # noqa: E402

_model = qlm.load("fr")
_freq = np.zeros(F.V)
for line in open(f"{F.D}/train.txt").readlines()[:F.N]:
    for w in line.split():
        _freq[F.wid[w]] += 1
_common = [i for i, w in enumerate(F.vocab) if w.isalpha() and _freq[i] >= 100]
_E = np.stack([np.asarray(_model.embed(F.vocab[i])) for i in _common])


def learn(sentences, word="wug"):
    return F.vector([s.split() for s in sentences], word)[0]


def nearest(vector, n=3):
    s = _E @ vector
    return [(F.vocab[_common[i]], round(float(s[i]), 2)) for i in np.argsort(-s)[:n]]
