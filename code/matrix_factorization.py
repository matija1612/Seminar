
import numpy as np


def loss_function(P, C, U, V, lambda_reg):
    """Računa vrijednost regularizirane funkcije gubitka."""

    predictions = U @ V.T

    error = np.sum(C * (P - predictions) ** 2)

    regularization = lambda_reg * (
        np.sum(U ** 2) + np.sum(V ** 2)
    )

    return error + regularization


def als(R, factors=3, iterations=20,
        beta=1.0, lambda_reg=0.1, seed=42):
    """Faktorizacija matrice implicitnih povratnih informacija."""

    m, n = R.shape

    # 1. Matrica binarnih preferencija
    P = (R > 0).astype(float)

    # 2. Matrica pouzdanosti
    C = 1 + beta * R

    # 3. Inicijalizacija matrica skrivenih čimbenika
    rng = np.random.default_rng(seed)

    U = rng.normal(0, 0.1, size=(m, factors))
    V = rng.normal(0, 0.1, size=(n, factors))

    I = np.eye(factors)

    # Pohranjujemo početnu vrijednost funkcije gubitka.
    loss_history = [
        loss_function(P, C, U, V, lambda_reg)
    ]

    # 4. Naizmjenično ažuriranje matrica U i V
    for _ in range(iterations):

        # Fiksiramo V i ažuriramo vektore korisnika.
        for i in range(m):

            c = C[i]

            A = V.T @ (c[:, None] * V) + lambda_reg * I

            b = V.T @ (c * P[i])

            U[i] = np.linalg.solve(A, b)

        # Fiksiramo U i ažuriramo vektore pjesama.
        for j in range(n):

            c = C[:, j]

            A = U.T @ (c[:, None] * U) + lambda_reg * I

            b = U.T @ (c * P[:, j])

            V[j] = np.linalg.solve(A, b)

        # Računamo gubitak nakon svake iteracije.
        loss = loss_function(P, C, U, V, lambda_reg)

        loss_history.append(loss)

    return U, V, loss_history


def factorization_recommend(R, U, V, user_index, top_n=5):
    """Preporučuje pjesme na temelju skrivenih čimbenika."""

    if not np.any(R[user_index] > 0):
        return []

    # Izračun predviđenih ocjena za odabranog korisnika
    scores = U[user_index] @ V.T

    recommendations = []

    # Uzimamo samo prethodno neposlušane pjesme.
    for j in range(R.shape[1]):

        if R[user_index, j] == 0:

            recommendations.append(
                (j, float(scores[j]))
            )

    # Sortiranje prema predviđenim ocjenama
    recommendations.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return recommendations[:top_n]
