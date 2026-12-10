"""FR's next-word prediction with chosen words' vectors replaced. A new word is tokenised as <unk>: its address
(query/key) and its HMM role are what the engine gives any unknown word. Only its word vector changes: the current
word's block of the state, and its value when attention reads it (FR: value == embedding). Reproduces the engine exactly
with no override."""
import numpy as np, qlm
from qlm import _engine
m = qlm.load("fr")
VAL = np.asarray(m.engine.value_table())

def predict(text, new=None, top=8):
    """new: {word: vector}. Returns (top list, probabilities over the vocabulary)."""
    new = new or {}
    words = m.words(text)
    ids = m.ids(words)
    e = _engine.explain(m.engine, ids, None)
    cur = words[-1]
    emb = np.asarray(new[cur]) if cur in new else np.asarray(_engine.embedding(m.engine, ids[-1]))
    earlier = [VAL[ids[p]] if words[p] not in new else np.asarray(new[words[p]]) for p in e["positions"]]
    read = np.asarray(e["weights"]) @ np.stack(earlier) if earlier else np.zeros(VAL.shape[1])
    state = np.concatenate([emb, read, np.asarray(e["roles"])])
    logits = np.asarray(m.readout(state))
    p = np.exp(logits - logits.max()); p /= p.sum()
    o = np.argsort(-p)[:top]
    return [(m.word(int(i)), round(float(p[i]) * 100, 2)) for i in o], p

if __name__ == "__main__":
    for t in ["the girl named lily had a red ball , and every day the girl named", "she wanted to play", "the dog"]:
        e = _engine.explain(m.engine, m.ids(m.words(t)), None)
        ref = _engine.softmax(e["logits"]); _, p = predict(t)
        print(f"{t!r}: max |p - engine| = {np.abs(p - np.asarray(ref)).max():.2e}")
