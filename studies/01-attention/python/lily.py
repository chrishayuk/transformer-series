import numpy as np

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

def attention(q, K, V):
    weights = softmax(K @ q)
    return weights, weights @ V

text = "a girl named Lily saw a cat . the girl named".split()
vocab = sorted(set(text))
def vec(word):
    return np.eye(len(vocab))[vocab.index(word)] * 2

past, now = text[:-1], text[-1]
V = np.stack([vec(t) for t in past])
q = vec(now)

K = np.stack([vec(t) for t in past])
w, out = attention(q, K, V)
print("key = the word itself:  finds", past[w.argmax()], " reads", vocab[out.argmax()])

K = np.stack([np.zeros(len(vocab))] + [vec(t) for t in past[:-1]])
w, out = attention(q, K, V)
print("key = the word before:  finds", past[w.argmax()], " reads", vocab[out.argmax()])
