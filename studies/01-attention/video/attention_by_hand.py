import numpy as np

#                  animal name colour
keys = np.array([[2, 0, 0],      # fact 1 is about an animal
                 [0, 2, 0],      # fact 2, a name
                 [0, 0, 2]])     # fact 3, a colour
words  = ["dog", "Lily", "brown", "Max"]
values = np.eye(4)[[0, 1, 2]]    # what each fact holds: dog, Lily, brown
query  = keys[1]                 # the question: name

# Find: score every key against the query.
scores = keys @ query
print("scores ", scores)

# Weigh: softmax turns scores into weights that add up to one.
def softmax(scores):
    weights = np.exp(scores - scores.max())
    return weights / weights.sum()

weights = softmax(scores)
print("weights", weights.round(3))

# Read: a blend of the values, each times its weight.
read = weights @ values
for word, amount in zip(words, read):
    print(f"  {word:6}{amount:.3f}")

# Attention, in four lines.
def attention(query, keys, values, distance=0):
    weights = softmax(keys @ query + distance)
    return weights, weights @ values

weights, read = attention(query, keys, values)
print("attention reads", words[read.argmax()])

# A sentence has an order: "dog ran to the", and the next word was "park".
sentence = ["dog", "ran", "to"]
vectors  = np.eye(3)                  # each word's key and value: its own vector
now      = np.zeros(3)                # the current word, "the", matches none of them
distance_scores = np.zeros(3)         # one score each for 3, 2 and 1 words back: learned

weights, read = attention(now, vectors, vectors, distance_scores)
print("weights", weights.round(2))

# Predict: a table turns what was read into a chance for each next word.
#                 park  bone
table = np.array([[0.0, 2.0],    # reading dog
                  [2.0, 0.0],    # reading ran
                  [1.0, 0.0]])   # reading to
expected = np.array([1, 0])      # the next word really was park

prediction = softmax(read @ table)
print("p(park)", prediction[0].round(2))

# How wrong was it, and which word would have helped?
error = prediction - expected
usefulness = -(vectors @ table @ error)               # reading more of each word: how much better?
credit = weights * (usefulness - weights @ usefulness)   # better than average: up; worse: down
print("usefulness", usefulness.round(2), " credit", credit.round(2))

# Learn: only the distance scores change; the table stays frozen.
for step in range(6):
    weights, read = attention(now, vectors, vectors, distance_scores)
    prediction = softmax(read @ table)
    print(f"round {step}  weights {weights.round(2)}  p(park) {prediction[0]:.2f}")
    error = prediction - expected
    usefulness = -(vectors @ table @ error)
    credit = weights * (usefulness - weights @ usefulness)
    distance_scores += 2.0 * credit
