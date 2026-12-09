import numpy as np


def random(X, y, k):
    "Random ranking seeded by the training labels"
    return np.random.default_rng(y).permutation(X.shape[1])[:k]
