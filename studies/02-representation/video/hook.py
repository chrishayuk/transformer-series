from learn import learn, nearest   # my model's embeddings: count, weight, squeeze. No model retraining.

sentences = open("story.txt").read().splitlines()
for k in range(1, 6):
    print(k, nearest(learn(sentences[:k]), n=1))
