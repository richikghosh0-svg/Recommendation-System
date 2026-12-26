import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from evaluate import load_ratings, time_split, evaluate, make_most_rated, DATA_DIR

GENRES = ["unknown", "Action", "Adventure", "Animation", "Children", "Comedy",
          "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
          "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]


def load_movies():
    cols = ["movie_id", "title", "release_date", "video_date", "url"] + GENRES
    return pd.read_csv(DATA_DIR / "u.item", sep="|", encoding="latin-1", names=cols)


def make_content_based(train, movies, liked_threshold=4):
    movies = movies.set_index("movie_id")
    ids = movies.index.to_numpy()
    id_to_row = {m: i for i, m in enumerate(ids)}
    X = normalize(movies[GENRES].to_numpy(dtype=float))

    # tiny popularity term, only to break ties between identical genre vectors
    pop = train["movie_id"].value_counts().reindex(ids).fillna(0).to_numpy()
    tie_break = 1e-6 * np.log1p(pop)

    liked = train[train["rating"] >= liked_threshold]
    profiles = {}
    for user, g in liked.groupby("user"):
        p = X[[id_to_row[m] for m in g["movie_id"]]].mean(axis=0)
        profiles[user] = normalize(p.reshape(1, -1)).ravel()

    def recommend(user, seen, k):
        if user not in profiles:
            return []
        scores = X @ profiles[user] + tie_break
        out = []
        for i in np.argsort(-scores):
            if ids[i] not in seen:
                out.append(ids[i])
                if len(out) == k:
                    break
        return out

    return recommend


if __name__ == "__main__":
    ratings = load_ratings()
    train, test = time_split(ratings)
    n_movies = ratings["movie_id"].nunique()
    movies = load_movies()

    results = {
        "Most rated": evaluate(make_most_rated(train), train, test, n_movies),
        "Content (genres)": evaluate(make_content_based(train, movies), train, test, n_movies),
    }
    print(pd.DataFrame(results).T.round(4))