# Who am I? Word vectors from the company a word keeps.
# Count the company, weight the surprising company (PPMI), squeeze it (SVD).
import numpy as np

corpus = [
    "the cat sat on the mat",
    "the dog sat on the rug",
    "the cat chased the ball",
    "the dog chased the ball",
    "lily threw the ball",
    "tom threw the kite",
    "lily ran to the park",
    "tom ran to the park",
]

words = sorted({w for s in corpus for w in s.split()})
index = {w: i for i, w in enumerate(words)}

# 1. Count the company: the words up to two either side
counts = np.zeros((len(words), len(words)))
for sentence in corpus:
    s = sentence.split()
    for i, w in enumerate(s):
        for j in range(max(0, i - 2), min(len(s), i + 3)):
            if j != i:
                counts[index[w], index[s[j]]] += 1

# 2. Weight the surprising company: how much more often than chance (PPMI)
expected = counts.sum(1, keepdims=True) * counts.sum(0, keepdims=True) / counts.sum()
with np.errstate(divide="ignore"):
    ppmi = np.maximum(np.log(counts / expected), 0)

# 3. Squeeze it: keep the three strongest directions (SVD)
U, S, _ = np.linalg.svd(ppmi)
vectors = U[:, :3] * S[:3]


def nearest(word, n=1):
    v = vectors[index[word]]
    sims = vectors @ v / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(v))
    return [(words[i], round(float(sims[i]), 3)) for i in np.argsort(-sims) if words[i] != word][:n]


if __name__ == "__main__":
    for w in ["cat", "lily", "ball", "mat"]:
        print(w, nearest(w))
