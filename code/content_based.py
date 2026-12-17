
import numpy as np
from similarity import min_max_normalize, cosine_similarity


def user_profile(R, X, user_index):
    """Izračunava težinski korisnički profil."""

    listening_counts = R[user_index]

    total_listens = np.sum(listening_counts)

    if total_listens == 0:
        return None

    profile = (listening_counts @ X) / total_listens

    return profile


def content_based_recommend(R, X, user_index, top_n=5):
    """Preporučuje pjesme na temelju njihovih značajki."""

    # 1. Normalizacija značajki pjesama
    X_normalized = min_max_normalize(X)

    # 2. Izračun korisničkog profila
    profile = user_profile(R, X_normalized, user_index)

    if profile is None or np.linalg.norm(profile) == 0:
        return []

    recommendations = []

    # 3. Usporedba profila s neposlušanim pjesmama
    for j in range(X.shape[0]):

        if R[user_index, j] == 0:

            if np.linalg.norm(X_normalized[j]) == 0:
                continue

            score = cosine_similarity(
                profile, X_normalized[j]
            )

            recommendations.append((j, score))

    # 4. Sortiranje prema kosinusnoj sličnosti
    recommendations.sort(
        key=lambda item: item[1],
        reverse=True
    )

    # 5. Odabir najbolje rangiranih pjesama
    return recommendations[:top_n]
