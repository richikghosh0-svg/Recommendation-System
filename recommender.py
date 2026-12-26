from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from evaluate import load_ratings
from content_based import load_movies, GENRES

DEFAULT_WEIGHTS = {"svd": 0.5, "knn": 1.0, "pop": 0.5}
MODEL_PATH = Path("models") / "hybrid.joblib"


def _z(S):
    std = S.std(axis=1, keepdims=True)
    std[std == 0] = 1
    return (S - S.mean(axis=1, keepdims=True)) / std


class HybridRecommender:
    def __init__(self, k_svd=30, n_neighbors=50, weights=None):
        self.k_svd = k_svd
        self.n_neighbors = n_neighbors
        self.weights = weights or DEFAULT_WEIGHTS

    def fit(self, ratings, movies):
        self.users = np.sort(ratings["user"].unique())
        self.movie_ids = np.sort(ratings["movie_id"].unique())
        self.u_idx = {u: i for i, u in enumerate(self.users)}
        self.m_idx = {m: i for i, m in enumerate(self.movie_ids)}
        self.titles = (
            movies.set_index("movie_id")["title"].reindex(self.movie_ids).to_numpy()
        )

        R = np.zeros((len(self.users), len(self.movie_ids)))
        R[ratings["user"].map(self.u_idx).to_numpy(),
          ratings["movie_id"].map(self.m_idx).to_numpy()] = ratings["rating"].to_numpy()
        self.R = R

        self.svd = TruncatedSVD(n_components=self.k_svd, random_state=42).fit(R)

        # --- similarity used for recommending (raw ratings, popularity-aware) ---
        norms = np.linalg.norm(R, axis=0)
        norms[norms == 0] = 1
        S = (R.T @ R) / np.outer(norms, norms)
        np.fill_diagonal(S, 0)
        drop = np.argsort(-S, axis=0)[self.n_neighbors:]
        for j in range(S.shape[1]):
            S[drop[:, j], j] = 0
        self.S = S

        # --- similarity used for the "similar movies" feature only ---
        seen = R > 0
        user_mean = R.sum(axis=1) / np.maximum(seen.sum(axis=1), 1)
        Rc = np.where(seen, R - user_mean[:, None], 0.0)
        n = np.linalg.norm(Rc, axis=0)
        n[n == 0] = 1
        S_cf = (Rc.T @ Rc) / np.outer(n, n)
        co = seen.T.astype(float) @ seen.astype(float)   # co-rater counts
        S_cf = S_cf * (co / (co + 20))                    # shrink low-evidence pairs
        X = normalize(
            movies.set_index("movie_id").loc[self.movie_ids, GENRES].to_numpy(dtype=float)
        )
        self.S_sim = 0.7 * S_cf + 0.3 * (X @ X.T)
        np.fill_diagonal(self.S_sim, 0)

        self.pop = np.log1p((R > 0).sum(axis=0))
        return self

    def _blend(self, R_rows):
        parts = {
            "svd": self.svd.transform(R_rows) @ self.svd.components_,
            "knn": R_rows @ self.S,
            "pop": np.tile(self.pop, (R_rows.shape[0], 1)),
        }
        return sum(self.weights[name] * _z(parts[name]) for name in self.weights)

    def _top(self, scores, seen_mask, k):
        scores = scores.copy()
        scores[seen_mask] = -np.inf
        return [
            (int(self.movie_ids[i]), self.titles[i], float(scores[i]))
            for i in np.argsort(-scores)[:k]
        ]

    def recommend_for_user(self, user, k=10):
        row = self.R[[self.u_idx[user]]]
        return self._top(self._blend(row)[0], row[0] > 0, k)

    def recommend_for_new_user(self, liked_movie_ids, k=10):
        row = np.zeros((1, len(self.movie_ids)))
        for m in liked_movie_ids:
            row[0, self.m_idx[m]] = 5
        return self._top(self._blend(row)[0], row[0] > 0, k)

    def recommend_for_profile(self, liked_movie_ids, disliked_movie_ids=(), k=10,
                              base_user=None, dislike_weight=0.5):
        """Recommendations that react instantly to like/dislike feedback.

        liked movies count as ratings of 5. Disliked movies are hidden and
        push down movies that are item-kNN neighbours of them. If base_user is
        given, that MovieLens user's real ratings are the starting profile.
        No retraining is needed: the blend is recomputed from the profile row.
        """
        n = len(self.movie_ids)
        row = self.R[[self.u_idx[base_user]]].copy() if base_user is not None else np.zeros((1, n))
        for m in liked_movie_ids:
            if m in self.m_idx:
                row[0, self.m_idx[m]] = 5
        bad = np.zeros((1, n))
        for m in disliked_movie_ids:
            if m in self.m_idx:
                bad[0, self.m_idx[m]] = 1
        row[bad > 0] = 0  # a disliked movie cannot also count as liked
        scores = self._blend(row)[0]
        if bad.any():
            scores = scores - dislike_weight * _z(bad @ self.S)[0]
        return self._top(scores, (row[0] > 0) | (bad[0] > 0), k)

    def similar_movies(self, movie_id, k=10):
        j = self.m_idx[movie_id]
        scores = self.S_sim[:, j].copy()
        scores[j] = -np.inf
        return [
            (int(self.movie_ids[i]), self.titles[i], float(scores[i]))
            for i in np.argsort(-scores)[:k]
        ]

    def liked_for_user(self, user, threshold=4):
        row = self.R[self.u_idx[user]]
        return [int(self.movie_ids[i]) for i in np.where(row >= threshold)[0]]

    def explain(self, movie_id, liked_movie_ids, n=2):
        """Titles of the liked movies that are real item-kNN neighbours of movie_id.

        Uses the same similarity matrix as the kNN part of the model, so a liked
        movie is only named if it genuinely contributed. Results ranked mainly by
        SVD or popularity may get no explanation. This is an approximation of the
        hybrid score, not an exact decomposition.
        """
        j = self.m_idx[movie_id]
        scored = [(self.S[self.m_idx[m], j], m) for m in liked_movie_ids if m in self.m_idx]
        scored = [(s, m) for s, m in sorted(scored, reverse=True)[:n] if s > 0]
        return [self.titles[self.m_idx[m]] for _, m in scored]

    def search(self, text):
        mask = np.array([text.lower() in t.lower() for t in self.titles])
        return [int(m) for m in self.movie_ids[mask]]

    def save(self, path=MODEL_PATH):
        Path(path).parent.mkdir(exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path=MODEL_PATH):
        return joblib.load(path)


if __name__ == "__main__":
    # import from the module so the saved pickle can be loaded by app.py
    from recommender import HybridRecommender as _Model

    rec = _Model().fit(load_ratings(), load_movies())
    rec.save()

    print("Existing user 1:")
    for _, title, score in rec.recommend_for_user(1):
        print(f"  {title}  ({score:.2f})")

    liked = [rec.search(t)[0] for t in
             ["Star Wars (1977)", "Empire Strikes Back", "Raiders of the Lost Ark"]]
    print("\nNew user who liked Star Wars, Empire, Raiders:")
    for _, title, score in rec.recommend_for_new_user(liked):
        print(f"  {title}  ({score:.2f})")

    print("\nMovies similar to Toy Story:")
    for _, title, score in rec.similar_movies(rec.search("Toy Story (1995)")[0], k=5):
        print(f"  {title}  ({score:.2f})")