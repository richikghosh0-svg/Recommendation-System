import numpy as np
import pandas as pd

from evaluate import load_ratings, time_split, evaluate, make_most_rated


def make_item_knn(train, n_neighbors=50, center=True):
    users = np.sort(train["user"].unique())
    movies = np.sort(train["movie_id"].unique())
    u_idx = {u: i for i, u in enumerate(users)}
    m_idx = {m: i for i, m in enumerate(movies)}

    R = np.zeros((len(users), len(movies)))
    rows = train["user"].map(u_idx).to_numpy()
    cols = train["movie_id"].map(m_idx).to_numpy()
    R[rows, cols] = train["rating"].to_numpy()

    if center:
        user_mean = train.groupby("user")["rating"].mean().reindex(users).to_numpy()
        observed = R > 0
        R = np.where(observed, R - user_mean[:, None], 0.0)

    # item-item cosine similarity
    norms = np.linalg.norm(R, axis=0)
    norms[norms == 0] = 1
    S = (R.T @ R) / np.outer(norms, norms)
    np.fill_diagonal(S, 0)

    # keep only the top n_neighbors per item
    drop = np.argsort(-S, axis=0)[n_neighbors:]
    for j in range(S.shape[1]):
        S[drop[:, j], j] = 0

    def recommend(user, seen, k):
        if user not in u_idx:
            return []
        scores = R[u_idx[user]] @ S
        out = []
        for i in np.argsort(-scores):
            if movies[i] not in seen:
                out.append(movies[i])
                if len(out) == k:
                    break
        return out

    return recommend


if __name__ == "__main__":
    ratings = load_ratings()
    train, test = time_split(ratings)
    n_movies = ratings["movie_id"].nunique()

    results = {
        "Most rated": evaluate(make_most_rated(train), train, test, n_movies),
        "Item-kNN (centered)": evaluate(make_item_knn(train), train, test, n_movies),
        "Item-kNN (raw)": evaluate(make_item_knn(train, center=False), train, test, n_movies),
    }
    print(pd.DataFrame(results).T.round(4))