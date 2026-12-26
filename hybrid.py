import itertools

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from evaluate import load_ratings, time_split, evaluate, make_most_rated
from content_based import load_movies, GENRES, make_content_based
from collaborative import make_item_knn


# ---------- score matrices (users x movies) ----------
def build_matrix(df, users, movies):
    u_idx = {u: i for i, u in enumerate(users)}
    m_idx = {m: i for i, m in enumerate(movies)}
    R = np.zeros((len(users), len(movies)))
    R[df["user"].map(u_idx).to_numpy(), df["movie_id"].map(m_idx).to_numpy()] = df["rating"].to_numpy()
    return R


def pop_scores(R):
    return np.tile(np.log1p((R > 0).sum(axis=0)), (R.shape[0], 1))


def svd_scores(R, k):
    svd = TruncatedSVD(n_components=k, random_state=42)
    return svd.fit_transform(R) @ svd.components_


def knn_scores(R, n_neighbors=50):
    norms = np.linalg.norm(R, axis=0)
    norms[norms == 0] = 1
    S = (R.T @ R) / np.outer(norms, norms)
    np.fill_diagonal(S, 0)
    drop = np.argsort(-S, axis=0)[n_neighbors:]
    for j in range(S.shape[1]):
        S[drop[:, j], j] = 0
    return R @ S


def content_scores(R, X, liked=4):
    P = (R >= liked).astype(float) @ X          # sum of liked movies' genre vectors
    return normalize(P) @ X.T


def zscore(S):
    std = S.std(axis=1, keepdims=True)
    std[std == 0] = 1
    return (S - S.mean(axis=1, keepdims=True)) / std


def recommender_from_scores(S, users, movies):
    u_idx = {u: i for i, u in enumerate(users)}
    m_idx = {m: i for i, m in enumerate(movies)}

    def recommend(user, seen, k):
        scores = S[u_idx[user]].copy()
        scores[[m_idx[m] for m in seen if m in m_idx]] = -np.inf
        return [movies[i] for i in np.argsort(-scores)[:k]]

    return recommend


def all_components(train, users, movies, X, k_svd):
    R = build_matrix(train, users, movies)
    return {
        "svd": zscore(svd_scores(R, k_svd)),
        "knn": zscore(knn_scores(R)),
        "content": zscore(content_scores(R, X)),
        "pop": zscore(pop_scores(R)),
    }


def blend(components, w):
    return sum(w[name] * components[name] for name in w)


if __name__ == "__main__":
    ratings = load_ratings()
    users = np.sort(ratings["user"].unique())
    movies = np.sort(ratings["movie_id"].unique())
    n_movies = len(movies)

    movie_df = load_movies().set_index("movie_id").loc[movies]
    X = normalize(movie_df[GENRES].to_numpy(dtype=float))

    train, test = time_split(ratings)            # test is touched only at the end
    train_sub, val = time_split(train)           # tuning happens here

    # 1) tune k for SVD on validation
    best_k, best_ndcg = None, -1
    for k in (10, 15, 20, 30, 50):
        R = build_matrix(train_sub, users, movies)
        rec = recommender_from_scores(svd_scores(R, k), users, movies)
        ndcg = evaluate(rec, train_sub, val, n_movies)["ndcg@10"]
        print(f"val SVD k={k}: NDCG {ndcg:.4f}")
        if ndcg > best_ndcg:
            best_k, best_ndcg = k, ndcg
    print("chosen k:", best_k)

    # 2) tune blend weights on validation
    comps = all_components(train_sub, users, movies, X, best_k)
    best_w, best_score = None, -1
    for ws in itertools.product([0, 0.5, 1], repeat=4):
        if sum(ws) == 0:
            continue
        w = dict(zip(["svd", "knn", "content", "pop"], ws))
        rec = recommender_from_scores(blend(comps, w), users, movies)
        score = evaluate(rec, train_sub, val, n_movies)["ndcg@10"]
        if score > best_score:
            best_w, best_score = w, score
    print("chosen weights:", best_w, f"(val NDCG {best_score:.4f})")

    # 3) retrain on full train, report on test once
    comps = all_components(train, users, movies, X, best_k)
    results = {
        "Most rated": evaluate(make_most_rated(train), train, test, n_movies),
        "Item-kNN (raw)": evaluate(make_item_knn(train, center=False), train, test, n_movies),
        f"SVD (k={best_k})": evaluate(recommender_from_scores(comps["svd"], users, movies), train, test, n_movies),
        "Hybrid": evaluate(recommender_from_scores(blend(comps, best_w), users, movies), train, test, n_movies),
    }
    table = pd.DataFrame(results).T.round(4)
    print(table)
    table.to_csv("results.csv")