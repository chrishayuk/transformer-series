"""Q1 smoke: per-head scores from a LARQL record + parity against HF GPT-2.

Usage: python q1_smoke.py runs/smoke.jsonl runs/smoke_tokens.txt T
"""
import json, sys
import numpy as np

rec_path, tok_path, T = sys.argv[1], sys.argv[2], int(sys.argv[3])
tokens = [int(x) for x in open(tok_path).read().strip().split(",")]
N, L, H = len(tokens), 12, 12

# LARQL attention: A[l, h, dest, src]
A = np.zeros((L, H, N, N))
readout = {}
for line in open(rec_path):
    e = json.loads(line)
    k = e.get("kind")
    if k == "head_write":
        for s in e["sources"]:
            A[e["layer"], e["head"], e["position"], s["position"]] = s["weight"]
    elif k == "readout":
        readout[e["position"]] = {t["id"]: t["logprob"] for t in e["tokens"]}

row_sums = A.sum(-1)
print(f"row-sum range (should be ~1, sink=0 for GPT-2): {row_sums.min():.6f} .. {row_sums.max():.6f}")

# Layout: BOS at 0, copy 1 at 1..T, copy 2 at T+1..2T.
dests = range(T + 1, 2 * T)  # BOS=0, copy1=1..T, copy2=T+1..2T; dest T+j -> source j+1, j=1..T-1
ind = np.mean([A[:, :, i, i - T + 1] for i in dests], axis=0)
prev = np.mean([A[:, :, i, i - 1] for i in range(2, N)], axis=0)

def top(m, name, n=8):
    idx = np.dstack(np.unravel_index(np.argsort(-m, axis=None), m.shape))[0][:n]
    print(f"top {name}: " + ", ".join(f"L{l}H{h}={m[l, h]:.3f}" for l, h in idx))

top(ind, "induction score")
top(prev, "previous-token score")

# In-context gain: logprob of the true next token, copy 1 vs copy 2
def lp(i):  # logprob at position i of token i+1
    return readout[i][tokens[i + 1]]
c1 = np.mean([lp(i) for i in range(1, T)])
c2 = np.mean([lp(i) for i in range(T + 1, 2 * T)])
print(f"mean logprob of next token: copy1 {c1:.3f}, copy2 {c2:.3f}")

# Parity against HF transformers (independent implementation)
import torch
from transformers import GPT2LMHeadModel
m = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager").eval()
with torch.no_grad():
    out = m(torch.tensor([tokens]), output_attentions=True)
hfA = np.stack([a[0].numpy() for a in out.attentions])  # [L, H, N, N]
hf_lp = torch.log_softmax(out.logits[0].double(), -1).numpy()
print(f"attention parity  max|LARQL-HF| = {np.abs(A - hfA).max():.2e}")
lp_diff = max(abs(readout[i][t] - hf_lp[i, t]) for i in readout for t in readout[i])
print(f"logprob parity    max|LARQL-HF| over lens tokens = {lp_diff:.2e}")
hf_ind = np.mean([hfA[:, :, i, i - T + 1] for i in dests], axis=0)
top(hf_ind, "HF induction score")
