"""E1 gate: the toy word vectors give the intended nearest neighbours, each by a margin."""
import pathlib, sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
import embeddings as e

EXPECTED = {"cat": "dog", "lily": "tom", "ball": "kite", "mat": "rug"}


def main():
    for word, want in EXPECTED.items():
        (first, s1), (second, s2) = e.nearest(word, n=2)
        assert first == want, f"{word}: nearest is {first}, expected {want}"
        assert s1 - s2 >= 1e-3, f"{word}: {first} {s1} beats {second} {s2} by too little"
        print(f"ok {word} -> {first} {s1:.3f} (next {second} {s2:.3f})")


if __name__ == "__main__":
    main()
