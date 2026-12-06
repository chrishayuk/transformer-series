"""Part 1 of the video: the model now (fr). Change where it looks, and it says cat.

    pip3 install numpy qlm-engine==0.2.1
    python3 qlm_now.py
"""
import qlm

model = qlm.load("fr")
text = "the dog wanted to play with the cat , so the dog ran to the"

print(model.predict(text, top=3))                  # park
print(model.predict(text, top=3, attend="dog"))    # all of its attention on "dog": cat
