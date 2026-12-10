from learn import learn, nearest

sentences = open("story-a.txt").read().splitlines()
print(nearest(learn(sentences)))
