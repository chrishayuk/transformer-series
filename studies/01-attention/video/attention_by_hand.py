import numpy as np

# Keys: what each fact is about.
#                 animal name colour
animal = np.array([2, 0, 0])
name   = np.array([0, 2, 0])
colour = np.array([0, 0, 2])

# Values: what each fact holds.
#               dog Lily brown Max
dog   = np.array([1, 0, 0, 0])
lily  = np.array([0, 1, 0, 0])
brown = np.array([0, 0, 1, 0])
max_  = np.array([0, 0, 0, 1])
words = ["dog", "Lily", "brown", "Max"]

keys   = np.array([animal, name, colour])
values = np.array([dog, lily, brown])
query  = name


# Find: score every key against the query.
scores = keys @ query
print("scores ", scores)


# Weigh: softmax turns the scores into weights that add up to one.
weights = np.exp(scores) / np.exp(scores).sum()
print("weights", weights.round(3))


# Read: a blend of the values, each times its weight.
read = weights @ values
for word, amount in zip(words, read):
    print(f"  {word:6}{amount:.3f}")


# A sentence has an order. Three earlier words; the word that came next was "park".
earlier = ["dog", "ran", "to"]
how_far = [3, 2, 1]                          # how many words back each one is
distance_score = {1: 0.0, 2: 0.0, 3: 0.0}    # one score per distance, learned; it starts at zero
vectors = np.eye(3)                          # each word's value is its own vector

def attend():
    scores = np.array([distance_score[d] for d in how_far])
    weights = np.exp(scores) / np.exp(scores).sum()
    return weights, weights @ vectors


# Predict: a prediction table turns what was read into a chance for each next word.
#                  park  bone
table = np.array([[0.0, 2.0],    # dog
                  [2.0, 0.0],    # ran
                  [1.0, 0.0]])   # to
park = 0

# Learn: the table stays frozen; only the distance scores change.
for step in range(6):
    weights, read = attend()
    guess = np.exp(read @ table) / np.exp(read @ table).sum()
    print(f"round {step}  weights {weights.round(2)}  p(park) {guess[park]:.2f}")
    error = guess.copy()
    error[park] -= 1                                          # what it predicted, against what came next
    usefulness = -(vectors @ table @ error)                   # would reading more of each word have helped?
    credit = weights * (usefulness - weights @ usefulness)    # better than average: up; worse: down
    for d, c in zip(how_far, credit):
        distance_score[d] += 2.0 * c
