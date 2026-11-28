import numpy as np

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

def attention(q, K, V):
    scores = K @ q
    weights = softmax(scores)
    return weights, weights @ V

animal, name, colour = np.eye(3) * 2
dog, lily, brown, max_ = np.eye(4)
words = ["dog", "Lily", "brown", "Max"]

K = np.stack([animal, name, colour])
V = np.stack([dog, lily, brown])

w, out = attention(name, K, V)
print(w.round(3), words[out.argmax()])

w, out = attention(colour, K, V)
print(w.round(3), words[out.argmax()])

K2 = np.stack([animal, name, name])
w, out = attention(name, K2, V)
print(w.round(3), out.round(3))

V2 = np.stack([dog, max_, brown])
w, out = attention(name, K, V2)
print(w.round(3), words[out.argmax()])
