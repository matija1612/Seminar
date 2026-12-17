
import numpy as np


def min_max_normalize(X):
    """Normalizira svaki stupac matrice značajki na interval [0, 1]."""

    X = np.asarray(X, dtype=float)

    minimum = np.min(X, axis=0)
    maximum = np.max(X, axis=0)

    ranges = maximum - minimum

    # Konstantne značajke preslikavamo u nulu.
    ranges[ranges == 0] = 1

    return (X - minimum) / ranges


def cosine_similarity(x, y):
    """Računa kosinusnu sličnost dvaju vektora."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    norm_x = np.linalg.norm(x)
    norm_y = np.linalg.norm(y)

    # Kosinusna sličnost nultih vektora nije definirana.
    # U implementaciji im pridružujemo vrijednost 0.
    if norm_x == 0 or norm_y == 0:
        return 0.0

    similarity = np.dot(x, y) / (norm_x * norm_y)

    return float(np.clip(similarity, -1.0, 1.0))
