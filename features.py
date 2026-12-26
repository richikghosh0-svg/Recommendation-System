"""Product features on top of HybridRecommender:
live feedback storage, trending content and the personalized homepage."""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from content_based import GENRES

FEEDBACK_PATH = Path("data") / "feedback.csv"
COLUMNS = ["profile", "movie_id", "action", "timestamp"]


# ---------------------------------------------------------------- feedback
class FeedbackStore:
    """Append-only CSV of like / dislike / clear events, one row per click."""

    def __init__(self, path=FEEDBACK_PATH):
        self.path = Path(path)

    def events(self):
        if not self.path.exists():
            return pd.DataFrame(columns=COLUMNS)
        return pd.read_csv(self.path)

    def add(self, profile, movie_id, action):
        """action: 'like', 'dislike' or 'clear' (removes the movie's feedback)."""
        self.path.parent.mkdir(exist_ok=True)
        row = pd.DataFrame([{
            "profile": profile,
            "movie_id": int(movie_id),
            "action": action,
            "timestamp": time.time(),
        }])
        row.to_csv(self.path, mode="a", header=not self.path.exists(), index=False)

    def state(self, profile):
        """The latest action per movie decides. Returns (liked, disliked), oldest first."""
        df = self.events()
        df = df[df["profile"] == profile].sort_values("timestamp", kind="stable")
        latest = df.drop_duplicates("movie_id", keep="last")
        liked = latest.loc[latest["action"] == "like", "movie_id"].astype(int).tolist()
        disliked = latest.loc[latest["action"] == "dislike", "movie_id"].astype(int).tolist()
        return liked, disliked

    def clear_profile(self, profile):
        df = self.events()
        df[df["profile"] != profile].to_csv(self.path, index=False)


# ---------------------------------------------------------------- trending
def trending(rec, ratings, events=None, k=10, half_life_days=30.0, min_events=5, exclude=(), only=None):
    """Recently popular, well-rated movies.

    Every rating is weighted by 0.5 ** (age / half_life), so activity in the last
    few weeks counts far more than old activity. The decayed volume is multiplied
    by a Bayesian-average rating (prior of 10 ratings at the global mean), so a
    burst of low ratings does not trend.

    Dataset ratings are aged relative to the newest rating in the dataset.
    Live like/dislike events are aged against the real clock and count as
    ratings of 5 and 1.
    """
    ref = ratings["timestamp"].max()
    frames = [pd.DataFrame({
        "movie_id": ratings["movie_id"].to_numpy(),
        "w": 0.5 ** ((ref - ratings["timestamp"].to_numpy()) / 86400.0 / half_life_days),
        "rating": ratings["rating"].to_numpy(dtype=float),
    })]
    if events is not None and len(events):
        ev = events[events["action"].isin(["like", "dislike"])]
        if len(ev):
            age_days = (time.time() - ev["timestamp"].to_numpy(dtype=float)) / 86400.0
            frames.append(pd.DataFrame({
                "movie_id": ev["movie_id"].astype(int).to_numpy(),
                "w": 0.5 ** (age_days / half_life_days),
                "rating": np.where(ev["action"] == "like", 5.0, 1.0),
            }))
    df = pd.concat(frames, ignore_index=True)

    g = df.groupby("movie_id").agg(vol=("w", "sum"), n=("w", "size"), total=("rating", "sum"))
    prior = df["rating"].mean()
    g["bayes"] = (10 * prior + g["total"]) / (10 + g["n"])
    g["score"] = g["vol"] * g["bayes"] / 5

    g = g[(g["n"] >= min_events) & g.index.isin(list(rec.m_idx))]
    if only is not None:
        g = g[g.index.isin(list(only))]
    g = g[~g.index.isin(list(exclude))].sort_values("score", ascending=False).head(k)
    return [(int(m), rec.titles[rec.m_idx[m]], float(s)) for m, s in g["score"].items()]


# ---------------------------------------------------------------- homepage
def genre_table(movies, movie_ids):
    """Movies x genres 0/1 table aligned with the recommender's movie ids."""
    return movies.set_index("movie_id").loc[movie_ids, GENRES]


def favourite_genre(taste_ids, genre_df):
    """Genre the user over-indexes on, compared with the whole catalogue."""
    ids = [m for m in taste_ids if m in genre_df.index]
    if not ids:
        return None
    share_user = genre_df.loc[ids].mean()
    share_all = genre_df.mean()
    counts = genre_df.loc[ids].sum()
    lift = (share_user / (share_all + 0.02)).drop("unknown", errors="ignore")
    lift = lift[counts.reindex(lift.index) >= min(2, len(ids))]
    return lift.idxmax() if len(lift) else None


def best_in_genre(rec, genre_df, genre, hide, k=5):
    """Popular, well-rated movies of one genre, scored like trending but over all time."""
    seen = rec.R > 0
    counts = seen.sum(axis=0)
    prior = rec.R[seen].mean()
    bayes = (10 * prior + rec.R.sum(axis=0)) / (10 + counts)
    score = np.log1p(counts) * bayes / 5
    in_genre = genre_df[genre].to_numpy() > 0
    out = []
    for i in np.argsort(-score):
        mid = int(rec.movie_ids[i])
        if in_genre[i] and mid not in hide:
            out.append((mid, rec.titles[i]))
            if len(out) == k:
                break
    return out


def build_homepage(rec, ratings, events, genre_df, fb_liked, fb_disliked, base_user=None, k=10,
                   genres=()):
    """Returns a list of sections: {"title", "items": [(movie_id, title)], "explain": bool}."""
    fb_liked = [m for m in fb_liked if m in rec.m_idx]
    fb_disliked = [m for m in fb_disliked if m in rec.m_idx]

    history = []
    taste = list(fb_liked)
    if base_user is not None:
        row = rec.R[rec.u_idx[base_user]]
        history = [int(rec.movie_ids[i]) for i in np.where(row > 0)[0]]
        liked_history = [m for m in rec.liked_for_user(base_user) if m not in fb_liked]
        taste = liked_history + fb_liked
    hide = set(history) | set(fb_liked) | set(fb_disliked)

    sections = []

    # optional genre filter (movies that have at least one of the chosen genres)
    allowed = None
    if genres:
        mask = genre_df[list(genres)].to_numpy().sum(axis=1) > 0
        allowed = {int(m) for m in genre_df.index[mask]}

    # 1) personalized picks (instantly reacts to feedback)
    n_fetch = len(rec.movie_ids) if allowed is not None else k
    picks = rec.recommend_for_profile(fb_liked, fb_disliked, k=n_fetch, base_user=base_user)
    if allowed is not None:
        picks = [p for p in picks if p[0] in allowed][:k]
    personalised = bool(taste)
    sections.append({
        "title": "Top picks for you" if personalised else "Popular to get you started",
        "items": [(m, t) for m, t, _ in picks],
        "explain": personalised,
    })

    # 2) "because you liked ..." rows, anchored on the latest likes
    if base_user is not None and not fb_liked:
        top_rated = [int(rec.movie_ids[i]) for i in np.where(rec.R[rec.u_idx[base_user]] == 5)[0]]
        anchors = top_rated[-2:]
    else:
        anchors = fb_liked[-2:]
    for m in reversed(anchors):
        sim = [(mid, t) for mid, t, _ in rec.similar_movies(m, k=60)
               if mid not in hide and (allowed is None or mid in allowed)][:5]
        if sim:
            sections.append({
                "title": f"Because you liked {rec.titles[rec.m_idx[m]]}",
                "items": sim,
                "explain": False,
            })

    # 3) favourite genre
    genre = favourite_genre(taste, genre_df)
    if genre:
        items = best_in_genre(rec, genre_df, genre, hide)
        if items:
            sections.append({"title": f"More {genre} for you", "items": items, "explain": False})

    # 4) trending
    trend = trending(rec, ratings, events, k=5, exclude=hide, only=allowed)
    if trend:
        sections.append({
            "title": "Trending now",
            "items": [(m, t) for m, t, _ in trend],
            "explain": False,
        })

    return sections, taste