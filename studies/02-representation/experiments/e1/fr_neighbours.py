"""E1 at scale (protocol.md): five nearest words to each pre-chosen word by FR's word vectors."""
import json, pathlib
import numpy as np
import qlm

here = pathlib.Path(__file__).parent
words = json.loads((here.parent / "e2" / "pairs.json").read_text())["e1_scale_words"]
m = qlm.load("fr")
vocab = list(m.vocab)
E = np.stack([np.asarray(m.embed(w)) for w in vocab])
E = E / np.linalg.norm(E, axis=1, keepdims=True)
out = {"engine_revision": qlm.ENGINE_REVISION, "neighbours": {}}
for w in words:
    sims = E @ E[vocab.index(w)]
    near = [(vocab[i], round(float(sims[i]), 4)) for i in np.argsort(-sims) if vocab[i] != w][:5]
    out["neighbours"][w] = near
    print(w, near)
(here / "out").mkdir(exist_ok=True)
(here / "out" / f"neighbours-{qlm.ENGINE_REVISION[:7]}.json").write_text(json.dumps(out, indent=1) + "\n")
