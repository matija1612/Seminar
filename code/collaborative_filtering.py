
import numpy as np
from similarity import cosine_similarity


def find_neighbors(R, user_index, k=3):
    """Pronalazi najviše k najsličnijih korisnika."""

    neighbors = []

    for i in range(R.shape[0]):

        # Ne uspoređujemo korisnika sa samim sobom.
        if i == user_index:
            continue

        similarity = cosine_similarity(
            R[user_index], R[i]
        )

        # Uzimamo samo korisnike s pozitivnom sličnošću.
        if similarity > 0:
            neighbors.append((i, similarity))

    # Sortiranje korisnika prema sličnosti
    neighbors.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return neighbors[:k]


def collaborative_recommend(R, user_index, k=3, top_n=5):
    """Preporučuje pjesme pomoću k najbližih korisnika."""

    # 1. Pronalaženje najbližih susjeda
    neighbors = find_neighbors(R, user_index, k)

    if not neighbors:
        return []

    # 2. Zbroj težina odabranih susjeda
    total_weight = sum(
        similarity for _, similarity in neighbors
    )

    recommendations = []

    # 3. Izračun ocjena neposlušanih pjesama
    for j in range(R.shape[1]):

        if R[user_index, j] == 0:

            weighted_sum = sum(
                similarity * R[i, j]
                for i, similarity in neighbors
            )

            score = weighted_sum / total_weight

            recommendations.append((j, score))

    # 4. Sortiranje pjesama prema ocjenama
    recommendations.sort(
        key=lambda item: item[1],
        reverse=True
    )

    # 5. Odabir najboljih preporuka
    return recommendations[:top_n]
