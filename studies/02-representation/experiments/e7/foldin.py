"""Fold a new word into FR's word vectors: exactly FR's recipe (q-lm v6/embed.py svd-64 on 100k ts sentences,
then rows scaled to length 1, as the engine stores them). Counting and one fixed projection; nothing is trained."""
import os, numpy as np, scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
D = os.path.expanduser("~/chris-source/esoteric/q-lm/data/ts"); N = 100000
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"); os.makedirs(HERE, exist_ok=True); CACHE = f"{HERE}/basis.npz"
vocab = open(f"{D}/vocab.txt").read().split(); wid = {w: i for i, w in enumerate(vocab)}
V = len(vocab); START, END, V2 = V + 1, V, V + 2; OFFS = (-2, -1, 1, 2)

def _counts(sentences, ids):
    rows, cols = [], []
    for s in sentences:
        seq = np.array([START, START] + [ids(w) for w in s] + [END, END])
        for oi, o in enumerate(OFFS):
            rows.append(seq[2:-2]); cols.append(oi * V2 + seq[2 + o: len(seq) - 2 + o])
    return np.concatenate(rows), np.concatenate(cols)

if os.path.exists(CACHE):
    z = np.load(CACHE); Vt, S, pc, tot = z["Vt"], z["S"], z["pc"], float(z["tot"]); P = sp.load_npz(f"{HERE}/P.npz")
else:
    train = [l.split() for l in open(f"{D}/train.txt")][:N]
    r, c = _counts(train, wid.__getitem__)
    M = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(V, 4 * V2)).tocsr(); M.sum_duplicates()
    tot = float(M.sum()); pw = np.asarray(M.sum(1)).ravel() / tot
    pc = np.asarray(M.sum(0)).ravel() ** 0.75; pc /= pc.sum()
    Mc = M.tocoo(); pmi = np.log(Mc.data / tot / (pw[Mc.row] * pc[Mc.col])); k = pmi > 0
    P = sp.csr_matrix((pmi[k], (Mc.row[k], Mc.col[k])), shape=M.shape)
    svd = TruncatedSVD(64, random_state=0, algorithm="randomized", n_iter=7); svd.fit(P)
    Vt, S = svd.components_, svd.singular_values_
    np.savez(CACHE, Vt=Vt, S=S, pc=pc, tot=tot); sp.save_npz(f"{HERE}/P.npz", P)

def ppmi_row(sentences, word):
    """The new word's PPMI row from its company in `sentences` (word order kept, START/END as in training)."""
    NEW = -1
    r, c = _counts(sentences, lambda w: NEW if w == word else wid.get(w, wid["<unk>"]))
    c = c[(r == NEW) & (c >= 0)]  # the new word as its own context has no column in the training basis (amendment 1)
    cnt = np.bincount(c, minlength=4 * V2).astype(float)
    pw = cnt.sum() / tot
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.where((cnt > 0) & (pc > 0), np.log(cnt / tot / (pw * pc)), 0.0)  # a context unseen in training has no column in the basis
    return np.maximum(pmi, 0.0), cnt

def vector(sentences, word):
    """FR's vector for `word` learned from `sentences` alone: PPMI row -> the SVD's context basis -> length 1."""
    p, cnt = ppmi_row(sentences, word)
    v = (Vt @ p) / np.sqrt(S)        # p V S^-1 * sqrt(S): the row's U * sqrt(S)
    n = np.linalg.norm(v)
    assert np.all(np.isfinite(v)), "non-finite vector"
    return (v / n if n > 0 else v), cnt
