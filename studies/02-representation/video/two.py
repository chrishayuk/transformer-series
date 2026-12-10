from learn import learn, nearest

print("running only ", nearest(learn(open("story.txt").read().splitlines())))
print("forest only  ", nearest(learn(open("story-two.txt").read().splitlines()[5:])))
print("both at once ", nearest(learn(open("story-two.txt").read().splitlines()), n=6))
