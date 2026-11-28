"""VP4 (docs/v3-intervene-3-source-value.md): an independent HF implementation of
LARQL's value-row intervention, compared with LARQL's intervened final logprobs.

HF decodes one token at a time with a DynamicCache. Right after source position s is
appended, the cached V row of (layer, head) at s is overwritten with the declared vector
(the same bytes LARQL read, from the LARQL capture file), exactly V1's semantics:
s's own read used the original row; every later position reads v'.

Also checks that HF's own unintervened V row at each captured address equals the LARQL
capture (capture parity).

Usage: vp4_hf_value_row.py <tokens csv> <declaration.json> <larql logprobs-out json> [<donor tokens csv>]
"""
import json, os, sys
from pathlib import Path
import numpy as np

os.environ["HF_HUB_OFFLINE"] = "1"
import torch
from transformers import DynamicCache, GPT2LMHeadModel

tokens = [int(t) for t in sys.argv[1].split(",")]
decl_path = Path(sys.argv[2])
larql_lp = np.array(json.loads(Path(sys.argv[3]).read_text())["logprobs"])
donor_tokens = [int(t) for t in sys.argv[4].split(",")] if len(sys.argv) > 4 else None

m = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager").eval()
head_dim = m.config.n_embd // m.config.n_head

# Declared rows: {(layer, kv_head, source_position): vector}
rows = {}
for e in json.loads(decl_path.read_text())["interventions"]:
    v = e.get("vector")
    for s in e["positions"]:
        if e["kind"] == "zero":
            rows[(e["layer"], e["kv_head"], s)] = np.zeros(head_dim, dtype=np.float32)
        elif isinstance(v, list):
            rows[(e["layer"], e["kv_head"], s)] = np.array(v, dtype=np.float32)
        else:
            cap = json.loads((decl_path.parent / v["file"]).read_text())
            hit = next(c for c in cap["captures"]
                       if (c["layer"], c["kv_head"], c["position"]) == (v["layer"], v["kv_head"], v["position"]))
            rows[(e["layer"], e["kv_head"], s)] = np.array(hit["values"], dtype=np.float32)


def decode(toks, overwrite):
    cache = DynamicCache()
    with torch.no_grad():
        for p, t in enumerate(toks):
            out = m(torch.tensor([[t]]), cache=cache, use_cache=True)
            for (l, h, s), vec in overwrite.items():
                if s == p:
                    cache.layers[l].values[0, h, s, :] = torch.from_numpy(vec)
    return torch.log_softmax(out.logits[0, -1].double(), -1).numpy(), cache


hf_lp, _ = decode(tokens, rows)
d = np.abs(hf_lp - larql_lp)
print(f"VP4 intervened final logprobs: max|LARQL-HF| = {d.max():.2e} over {d.size} tokens; "
      f"top1 LARQL {int(np.argmax(larql_lp))} HF {int(np.argmax(hf_lp))}")

if donor_tokens is not None:
    _, cache = decode(donor_tokens, {})
    diffs = [float(np.abs(cache.layers[l].values[0, h, s].numpy() - vec).max())
             for (l, h, s), vec in rows.items() if vec.any()]
    if diffs:
        print(f"capture parity: max|LARQL capture - HF donor V row| = {max(diffs):.2e}")
    else:
        print("capture parity: no captured vectors in this declaration")
