"""Writes web/game.json for panel 05 (YOU vs MY AI): E7's registered draw 0 for three hidden words, the slice of FR's
SVD context basis those sentences touch, and Python's own guesses after every sentence (for tests/verify.mjs).

The challenges were chosen after E7's confirmation run, for the screen: running and important (reliable), puppy (the
piloted word, slow). Their rates over 20 draws are included and shown.

    python3 -I web/export_game.py
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments", "e7"))
import run as R  # noqa: E402

CHALLENGES = [("running", 8), ("important", 6), ("puppy", 32)]
res = json.load(open(os.path.join(HERE, "..", "experiments", "e7", "out", f"e7-{R.qlm.ENGINE_REVISION[:7]}.json")))
by_word = {r["word"]: r for r in res["results"] + [res["hook"]]}

F, m = R.F, R.m
cols, out = set(), []
for word, n in CHALLENGES:
    teach = R.hide(R.draw(word, 0)[0][:n], word)
    steps = []
    for k in range(1, n + 1):
        v = F.vector(teach[:k], R.NEW)[0]
        s = R.E @ v
        o = np.argsort(-s)[:3]
        steps.append({"top": [[F.vocab[int(R.common[i])], round(float(s[i]), 6)] for i in o], "rank": R.rank(v, word)})
    for s in teach:  # the columns the counting step can touch
        seq = [F.START, F.START] + [-1 if w == R.NEW else F.wid.get(w, F.wid["<unk>"]) for w in s] + [F.END, F.END]
        for i in range(2, len(seq) - 2):
            if seq[i] == -1:
                for oi, o_ in enumerate(F.OFFS):
                    c = seq[i + o_]
                    if c >= 0:
                        cols.add(oi * F.V2 + c)
    rates = {k: by_word[word]["k"][str(k)]["rank1"] for k in (4, 8, 16, 32, 64)}
    out.append({"word": word, "sentences": [" ".join(s) for s in teach], "python": steps, "rank1_of_20": rates})

cols = sorted(cols)
game = {
    "engine_revision": R.qlm.ENGINE_REVISION,
    "new": R.NEW,
    "V": F.V, "V2": F.V2, "offsets": list(F.OFFS), "tot": F.tot,
    "columns": cols,
    "pc": [float(F.pc[c]) for c in cols],
    "basis": [[float(x) for x in (F.Vt[:, c] / np.sqrt(F.S))] for c in cols],  # each column's 64 numbers, S^-1/2 applied
    "common": [int(i) for i in R.common],
    "challenges": out,
    "uses": {  # recorded: the full model's prediction needs the whole engine
        "frame": "she learned that it ' s wug", "k": 6,
        "untaught": None, "taught": None, "real": None,
    },
}
teach = R.hide(R.draw("important", 0)[0][:6], "important")
v = F.vector(teach, R.NEW)[0]
f = "she learned that it ' s important"
g = f.replace("important", R.NEW)
pick = lambda top: [[w, p] for w, p in top[:3]]
game["uses"].update(untaught=pick(R.P.predict(g, top=3)[0]), taught=pick(R.P.predict(g, {R.NEW: v}, top=3)[0]),
                    real=pick(R.P.predict(f, top=3)[0]))
assert all(w in m.index for w in F.vocab[:5])
with open(os.path.join(HERE, "game.json"), "w") as fh:
    json.dump(game, fh, separators=(",", ":"))
print(f"{len(cols)} columns; {os.path.getsize(os.path.join(HERE, 'game.json')) / 1e3:.0f} kB")
for c in out:
    print(c["word"], [s["top"][0][0] for s in c["python"]])
print("uses:", game["uses"])
