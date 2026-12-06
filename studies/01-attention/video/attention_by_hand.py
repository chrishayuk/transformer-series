import numpy as np

#                  animal name colour
keys = np.array([[2, 0, 0],      # an animal
                 [0, 2, 0],      # a name
                 [0, 0, 2]])     # a colour
words  = ["dog", "Lily", "brown"]
values = np.eye(3)               # dog, Lily, brown: one slot each
query  = np.array([0, 2, 0])     # what I'm looking for: a name

# Find: which keys match the query?
scores = keys @ query
print("scores ", scores)

# Weigh: softmax turns scores into weights that add up to one.
def softmax(scores):
    e = np.exp(scores - scores.max())   # taking away the biggest keeps the numbers small
    return e / e.sum()

weights = softmax(scores)
print("weights", weights.round(3))

# Read: each value times its weight, added up.
read = weights @ values
for word, amount in zip(words, read):
    print(f"  {word:6}{amount:.1%}")

# Attention, in four lines.
def attention(query, keys, values):
    scores = keys @ query
    weights = softmax(scores)
    return weights @ values

read = attention(query, keys, values)
print("attention reads", words[read.argmax()])

# Something to learn: "dog ran to the", and the next word was "park".
sentence = ["dog", "ran", "to"]
values = np.eye(3)                 # each earlier word, as its own list of numbers
distance_scores = np.zeros(3)      # one score for each place back: nobody sets these
weights = softmax(distance_scores)
print("weights", weights.round(2))

# Predict: a table turns what was read into a chance for each next word.
#                 park  bone
table = np.array([[0.0, 2.0],    # reading dog
                  [2.0, 0.0],    # reading ran
                  [1.0, 0.0]])   # reading to
expected = np.array([1, 0])      # the next word really was park
read = weights @ values
prediction = softmax(read @ table)
print("p(park)", prediction[0].round(2))

# What did I predict, what should it have been, and which word would have helped?
error = prediction - expected
usefulness = -(values @ table @ error)                   # reading more of each word: how much better?
credit = weights * (usefulness - weights @ usefulness)   # more useful than average: up; less: down
print("usefulness", usefulness.round(2), " credit", credit.round(2))

# Learn: the same steps, in a loop. Only the distance scores change.
for step in range(6):
    weights = softmax(distance_scores)
    read = weights @ values
    prediction = softmax(read @ table)
    print(f"round {step}  weights {weights.round(2)}  p(park) {prediction[0]:.2f}")
    error = prediction - expected
    usefulness = -(values @ table @ error)
    credit = weights * (usefulness - weights @ usefulness)
    distance_scores += 2.0 * credit
