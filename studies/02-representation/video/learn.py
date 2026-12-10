"""Study 02's two helpers for the episode's Q-LM shots.

learn: a new word's embedding from a few sentences, by Q-LM FR's own recipe: count the word's company (two words
either side, sentence start and end included), weight it against FR's 100,000 training sentences (PPMI), and squeeze
it with FR's fixed projection (from its SVD). Nothing in the model is retrained, and nothing else moves.
nearest: the common words (seen at least 100 times in those sentences) whose embeddings point most the same way, as
in experiment E7 and the browser game.

Reads fr-basis.npz (written by export_basis.py from experiments/e7/foldin.py; checked against it in tests/run.sh)."""
import os
import numpy as np
import qlm

_z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fr-basis.npz"))
_B, _pc, _tot = _z["B"].astype(np.float64), _z["pc"].astype(np.float64), float(_z["tot"])
_vocab = [str(w) for w in _z["vocab"]]; _wid = {w: i for i, w in enumerate(_vocab)}
_V = len(_vocab); _START, _END, _V2 = _V + 1, _V, _V + 2
_common = _z["common"]
_model = qlm.load("fr")
_E = np.stack([np.asarray(_model.embed(_vocab[i])) for i in _common])


def learn(sentences, word="wug"):
    counts = np.zeros(4 * _V2)
    for sentence in sentences:
        s = sentence.split()
        seq = [_START, _START] + [-1 if w == word else _wid.get(w, _wid["<unk>"]) for w in s] + [_END, _END]
        for i in range(2, len(seq) - 2):
            if seq[i] != -1:
                continue
            for k, offset in enumerate((-2, -1, 1, 2)):     # its company, by where it stands
                c = seq[i + offset]
                if c >= 0:                                  # the new word as its own neighbour has no column
                    counts[k * _V2 + c] += 1
    chance = counts.sum() / _tot * _pc
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = np.where((counts > 0) & (_pc > 0), np.log(counts / _tot / chance), 0.0)
    v = _B @ np.maximum(weights, 0)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def nearest(vector, n=3):
    s = _E @ vector
    return [(_vocab[_common[i]], round(float(s[i]), 2)) for i in np.argsort(-s)[:n]]
