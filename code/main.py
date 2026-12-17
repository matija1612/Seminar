
import numpy as np

from data import users, songs, feature_names, X, R

from similarity import min_max_normalize

from content_based import (
    user_profile,
    content_based_recommend
)

from collaborative_filtering import (
    find_neighbors,
    collaborative_recommend
)

from matrix_factorization import (
    als,
    factorization_recommend
)


def print_recommendations(title, recommendations):
    """Ispisuje rangiranu listu preporučenih pjesama."""

    print("\n" + title)
    print("-" * 50)

    if not recommendations:
        print("Nema dostupnih preporuka.")
        return

    for rank, (j, score) in enumerate(recommendations, start=1):
        print(f"{rank}. Pjesma {songs[j]} | Ocjena: {score:.4f}")


def main():

    # Odabir korisnika i parametara algoritama
    user_index = users.index("Ana")
    top_n = 5
    k = 3

    print("=" * 50)
    print("SUSTAV ZA PREPORUČIVANJE GLAZBE")
    print("=" * 50)

    print(f"\nBroj korisnika: {len(users)}")
    print(f"Broj pjesama: {len(songs)}")
    print(f"Odabrani korisnik: {users[user_index]}")

    # Prikaz povijesti slušanja
    print("\nPovijest slušanja:")

    for j in range(len(songs)):
        if R[user_index, j] > 0:
            print(
                f"Pjesma {songs[j]}: "
                f"{int(R[user_index, j])} slušanja"
            )

    # 1. PREPORUČIVANJE NA TEMELJU SADRŽAJA

    X_normalized = min_max_normalize(X)

    profile = user_profile(R, X_normalized, user_index)

    print("\nTežinski korisnički profil:")

    if profile is not None:
        for name, value in zip(feature_names, profile):
            print(f"{name}: {value:.4f}")

    content_results = content_based_recommend(
        R, X, user_index, top_n=top_n
    )

    print_recommendations(
        "1. Preporučivanje na temelju sadržaja",
        content_results
    )

    # 2. SURADNIČKO FILTRIRANJE

    neighbors = find_neighbors(R, user_index, k=k)

    print("\nNajbliži korisnici:")

    for i, similarity in neighbors:
        print(f"{users[i]}: {similarity:.4f}")

    collaborative_results = collaborative_recommend(
        R, user_index, k=k, top_n=top_n
    )

    print_recommendations(
        "2. Suradničko filtriranje",
        collaborative_results
    )

    # 3. FAKTORIZACIJA MATRICA

    U, V, loss_history = als(
        R,
        factors=3,
        iterations=20,
        beta=1.0,
        lambda_reg=0.1,
        seed=42
    )

    print("\nRezultati ALS algoritma:")
    print(f"Početni gubitak: {loss_history[0]:.4f}")
    print(f"Konačni gubitak: {loss_history[-1]:.4f}")

    factorization_results = factorization_recommend(
        R, U, V, user_index, top_n=top_n
    )

    print_recommendations(
        "3. Faktorizacija matrica",
        factorization_results
    )


if __name__ == "__main__":
    main()
