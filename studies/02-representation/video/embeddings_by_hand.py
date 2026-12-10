import numpy as np

# Twelve short sentences. Nobody says what any word means.
corpus = [
    "the cat sat on the mat",     "the dog sat on the rug",
    "the cat chased the ball",    "the dog chased the ball",
    "lily threw the ball",        "tom threw the kite",
    "lily ran to the park",       "tom ran to the park",
    "the bat flew into the cave", "the bird flew into the tree",
    "tom hit the ball with the bat", "lily hit the ball with the stick",
]
words = sorted({w for s in corpus for w in s.split()})
index = {w: i for i, w in enumerate(words)}

# Count: for every word, the words up to two either side of it.
counts = np.zeros((len(words), len(words)))
for sentence in corpus:
    s = sentence.split()
    for i, w in enumerate(s):
        for j in range(max(0, i - 2), min(len(s), i + 3)):
            if j != i:
                counts[index[w], index[s[j]]] += 1
print("cat keeps company with", {words[j]: int(n) for j, n in enumerate(counts[index["cat"]]) if n})

# Weight: how much more often than chance? (PPMI: "the" is next to everything, so it counts for little)
def weight(counts):
    chance = counts.sum(1, keepdims=True) * column_totals / grand_total
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(np.maximum(np.log(counts / chance), 0))

column_totals, grand_total = counts.sum(0), counts.sum()
weights = weight(counts)
print("cat's weights", {words[j]: round(float(x), 2) for j, x in enumerate(weights[index["cat"]]) if x})

# Squeeze: keep three numbers per word, the three strongest patterns (SVD).
U, S, Vt = np.linalg.svd(weights)
squeeze = Vt[:3].T                  # a fixed projection: long rows of weights in, three numbers out
vectors = weights @ squeeze         # every word's embedding
print("cat's embedding", vectors[index["cat"]].round(2))

def nearest(v, n=2, skip=()):
    sims = vectors @ v / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(v))
    return [(words[i], round(float(sims[i]), 2)) for i in np.argsort(-sims) if words[i] not in skip][:n]

for w in ["cat", "lily", "ball"]:
    print(w, "is nearest to", nearest(vectors[index[w]], skip={w}))

# A new word, into the same space: count its company, weight it, squeeze it the same way. Nothing else moves.
def new_word(sentences, word="wug"):
    row = np.zeros((1, len(words)))
    for sentence in sentences:
        s = sentence.split()
        for i in [i for i, w in enumerate(s) if w == word]:
            for j in range(max(0, i - 2), min(len(s), i + 3)):
                if j != i and s[j] in index:
                    row[0, index[s[j]]] += 1
    return (weight(row) @ squeeze)[0]

wug = new_word(["the wug chased the ball", "the wug sat on the rug"])
print("a wug is nearest to", nearest(wug))

# The flaw: one embedding per word, whatever the sentence.
bat = vectors[index["bat"]]
print("bat is nearest to", nearest(bat, n=3, skip={"bat"}), "in every sentence")

# Episode one's attention: find, weigh, read.
def softmax(scores):
    e = np.exp(scores - scores.max())
    return e / e.sum()

def attention(query, keys, values):
    scores = keys @ query
    weights = softmax(scores)
    return weights @ values

# Add what attention reads from the words before it to the word itself. (Like GPT-2, it can't see ahead.)
def in_context(sentence, word):
    s = sentence.split()
    before = np.array([vectors[index[w]] for w in s[:s.index(word)]])
    v = vectors[index[word]]
    return v + attention(v, before, before)

def bird_or_stick(v):
    sims = {w: float(v @ vectors[index[w]] / (np.linalg.norm(v) * np.linalg.norm(vectors[index[w]]))) for w in ("bird", "stick")}
    return max(sims, key=sims.get), {w: round(x, 2) for w, x in sims.items()}

for sentence in ["the bird flew with the bat", "lily hit the ball with the bat"]:
    print(f"{sentence:32}", bird_or_stick(in_context(sentence, "bat")))
