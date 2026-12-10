"""Writes web/bat.json for the bat panel: video/embeddings_by_hand.py's twelve sentences and the 3-number embeddings
it builds (count, weight, squeeze), and Python's own answer for its two sentences (for tests/verify.mjs).

    python3 web/export_bat.py
"""
import io, json, os, runpy, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(os.path.join(HERE, "..", "video", "embeddings_by_hand.py"))
out = {"corpus": g["corpus"], "words": g["words"], "vectors": [[float(x) for x in v] for v in g["vectors"]],
       "python": {s: g["bird_or_stick"](g["in_context"](s, "bat")) for s in ["the bird flew with the bat", "lily hit the ball with the bat"]}}
json.dump(out, open(os.path.join(HERE, "bat.json"), "w"), indent=0)
print(out["python"])
