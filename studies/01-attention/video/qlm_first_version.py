"""Parts 4 and 5 of the video: the first version of the model (bc), taken apart.

    pip3 install numpy qlm-engine==0.2.1
    python3 qlm_first_version.py
"""
import qlm

model = qlm.load("bc")

# Part 4: the same query, keys and values, and the same find, weigh, read.
text = "the dog wanted to play with the cat , so the dog ran to the"
ctx = model.context(text)

query = model.query(ctx.current)
keys = model.keys(ctx.words)
values = model.values(ctx.words)

scores = model.content_scores(query, keys)                     # find: how well does each word match?
scores += model.distance_scores(ctx.distances)                 # how far back is it?
scores += model.query_distance_scores(query, ctx.distances)    # how far back does this word like to look?
weights = qlm.softmax(scores)                                  # weigh
read = weights @ values                                        # read

print("attention:       ", model.top(weights, ctx.words, 3))
print("nearest the read:", model.nearest(read, 5))
print("with the read:   ", model.predict(text, top=3))
print("without the read:", model.predict(text, top=3, read=False))

# Part 5: the name it didn't copy.
text = "the girl named lily had a red ball , and every day the girl named"
print()
print("prediction:      ", model.predict(text, top=3))
print("lily's row:      ", model.attention(text).row("lily"))
names = ["lily", "tim", "timmy"]
print("the read adds:   ", dict(zip(names, [round(part["read"], 2) for part in model.logit_parts(text, names)])))
