from pathlib import Path

import numpy as np
import pandas as pd

from metrics import precision_at_k, recall_at_k, ndcg_at_k, coverage

K = 10
RELEVANT_THRESHOLD = 4
DATA_DIR = Path("data") / "ml-100k"


def load_ratings():
    return pd.read_csv(
        DATA_DIR / "u.data",
        sep="\t",
        names=["user", "movie_id", "rating", "timestamp"],
    )


def time_split(ratings, test_frac=0.2):
    """Hold out each user's most recent test_frac of ratings."""
    ratings = ratings.sort_values(["user", "timestamp"]).reset_index(drop=True)
    position = ratings.groupby("user").cumcount()
    n_ratings = ratings.groupby("user")["rating"].transform("size")
    cutoff = np.floor(n_ratings * (1 - test_frac))
    is_test = position >= cutoff
    return ratings[~is_test], ratings[is_test]


def evaluate(recommend_fn, train, test, n_movies, k=K):
    """recommend_fn(user, seen_set, k) -> ordered list of movie_ids."""
    relevant_by_user = (
        test[test["rating"] >= RELEVANT_THRESHOLD]
        .groupby("user")["movie_id"]
        .apply(set)
        .to_dict()
    )
    seen_by_user = train.groupby("user")["movie_id"].apply(set).to_dict()

    precisions, recalls, ndcgs, all_recs = [], [], [], []
    for user, relevant in relevant_by_user.items():
        recs = recommend_fn(user, seen_by_user.get(user, set()), k)
        precisions.append(precision_at_k(recs, relevant, k))
        recalls.append(recall_at_k(recs, relevant, k))
        ndcgs.append(ndcg_at_k(recs, relevant, k))
        all_recs.append(recs)

    return {
        "users_evaluated": len(relevant_by_user),
        "precision@10": np.mean(precisions),
        "recall@10": np.mean(recalls),
        "ndcg@10": np.mean(ndcgs),
        "coverage": coverage(all_recs, n_movies),
    }


# ---------- Baselines ----------
def make_most_rated(train):
    ranked = train["movie_id"].value_counts().index.tolist()

    def recommend(user, seen, k):
        return [m for m in ranked if m not in seen][:k]

    return recommend


def make_top_rated(train, min_ratings=20):
    stats = train.groupby("movie_id")["rating"].agg(["mean", "count"])
    stats = stats[stats["count"] >= min_ratings].sort_values("mean", ascending=False)
    ranked = stats.index.tolist()

    def recommend(user, seen, k):
        return [m for m in ranked if m not in seen][:k]

    return recommend


if __name__ == "__main__":
    ratings = load_ratings()
    train, test = time_split(ratings)
    n_movies = ratings["movie_id"].nunique()
    print(f"Train: {len(train)}  Test: {len(test)}")

    results = {
        "Most rated": evaluate(make_most_rated(train), train, test, n_movies),
        "Top rated (min 20)": evaluate(make_top_rated(train), train, test, n_movies),
    }
    print(pd.DataFrame(results).T.round(4))