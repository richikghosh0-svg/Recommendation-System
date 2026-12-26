import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from evaluate import load_ratings, time_split, evaluate, make_most_rated
from collaborative import make_item_knn


def make_svd(train, k=50, seed=42):
    users = np.sort(train["user"].unique())
    movies = np.sort(train["movie_id"].unique())
    u_idx = {u: i for i, u in enumerate(users)}
    m_idx = {m: i for i, m in enumerate(movies)}

    R = np.zeros((len(users), len(movies)))
    R[train["user"].map(u_idx).to_numpy(), train["movie_id"].map(m_idx).to_numpy()] = train["rating"].to_numpy()

    svd = TruncatedSVD(n_components=k, random_state=seed)
    U = svd.fit_transform(R)
    R_hat = U @ svd.components_  # predicted score for every user-movie pair

    def recommend(user, seen, k_rec):
        if user not in u_idx:
            return []
        scores = R_hat[u_idx[user]]
        out = []
        for i in np.argsort(-scores):
            if movies[i] not in seen:
                out.append(movies[i])
                if len(out) == k_rec:
                    break
        return out

    return recommend


if __name__ == "__main__":
    ratings = load_ratings()
    train, test = time_split(ratings)
    n_movies = ratings["movie_id"].nunique()

    results = {
        "Most rated": evaluate(make_most_rated(train), train, test, n_movies),
        "Item-kNN (raw)": evaluate(make_item_knn(train, center=False), train, test, n_movies),
    }
    for k in (10, 20, 50, 100):
        results[f"SVD (k={k})"] = evaluate(make_svd(train, k=k), train, test, n_movies)
    print(pd.DataFrame(results).T.round(4))