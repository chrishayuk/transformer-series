"""The two changes from the browser (panel 01), in code.

    python3 change_value_and_key.py

The video makes these changes by clicking: the value Lily becomes Max, and the third
key becomes "name". Here they are with the same numbers as attention_by_hand.py.
"""
import numpy as np


def softmax(scores):
    e = np.exp(scores - scores.max())
    return e / e.sum()


def attention(query, keys, values):
    scores = keys @ query
    weights = softmax(scores)
    return weights, weights @ values


def show(title, keys, values, words):
    weights, read = attention(query, keys, values)
    print(title)
    print("  weights", weights.round(3))
    print("  read   ", "  ".join(f"{word} {amount:.1%}" for word, amount in zip(words, read) if amount > 0.0005))


#                  animal name colour
keys = np.array([[2, 0, 0],      # an animal
                 [0, 2, 0],      # a name
                 [0, 0, 2]])     # a colour
words = ["dog", "Lily", "brown", "Max"]
values = np.eye(4)[[0, 1, 2]]    # dog, Lily, brown (Max has a slot too, not used yet)
query = np.array([0, 2, 0])      # what I'm looking for: a name

show("As it starts", keys, values, words)

# Change a value: the second card holds Max. The weights don't move; what is read does.
show("Change a value: Lily becomes Max", keys, np.eye(4)[[0, 3, 2]], words)

# Change a key: the third card's key says "name" too. Two keys match, so the weight splits.
changed = keys.copy()
changed[2] = [0, 2, 0]
show("Change a key: the third key becomes name", changed, values, words)
