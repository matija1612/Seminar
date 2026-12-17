
import numpy as np

# Korisnici sustava
users = ["Ana", "Marko", "Petra", "Luka", "Mia", "Ivan"]

# Pjesme dostupne u sustavu
songs = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]

# Nazivi glazbenih značajki
feature_names = [
    "Tempo",
    "Energičnost",
    "Plesnost",
    "Akustičnost"
]

# Matrica značajki pjesama
# Redci predstavljaju pjesme, a stupci značajke.
X = np.array([
    [120, 0.85, 0.80, 0.10],
    [125, 0.90, 0.75, 0.15],
    [ 75, 0.25, 0.30, 0.90],
    [ 95, 0.45, 0.55, 0.65],
    [130, 0.95, 0.85, 0.05],
    [ 80, 0.30, 0.25, 0.85],
    [115, 0.70, 0.90, 0.20],
    [140, 0.90, 0.45, 0.10],
    [100, 0.55, 0.60, 0.50],
    [ 70, 0.15, 0.20, 0.95]
], dtype=float)

# Matrica korisnik–pjesma
# Element r_ij označava broj slušanja pjesme j
# od strane korisnika i.
R = np.array([
    [8, 6, 0, 0, 4, 0, 0, 0, 0, 0],
    [7, 5, 0, 4, 6, 0, 8, 0, 3, 0],
    [0, 1, 9, 6, 0, 7, 0, 0, 2, 8],
    [5, 7, 0, 0, 9, 0, 3, 8, 0, 0],
    [0, 0, 8, 5, 0, 9, 0, 0, 4, 7],
    [3, 0, 0, 7, 0, 0, 5, 6, 8, 0]
], dtype=float)
