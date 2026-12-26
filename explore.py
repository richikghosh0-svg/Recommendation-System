import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATA_DIR = Path("data")
URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

# --- Download once ---
if not (DATA_DIR / "ml-100k").exists():
    DATA_DIR.mkdir(exist_ok=True)
    zip_path = DATA_DIR / "ml-100k.zip"
    print("Downloading MovieLens 100K...")
    urllib.request.urlretrieve(URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA_DIR)

# --- Load ---
ratings = pd.read_csv(
    DATA_DIR / "ml-100k" / "u.data",
    sep="\t",
    names=["user", "movie_id", "rating", "timestamp"],
)
movies = pd.read_csv(
    DATA_DIR / "ml-100k" / "u.item",
    sep="|",
    encoding="latin-1",
    usecols=[0, 1, 2],
    names=["movie_id", "title", "release_date"],
)
ratings["datetime"] = pd.to_datetime(ratings["timestamp"], unit="s")

# --- Basic facts ---
n_users = ratings["user"].nunique()
n_movies = ratings["movie_id"].nunique()
n_ratings = len(ratings)
sparsity = 1 - n_ratings / (n_users * n_movies)

print(f"Users: {n_users}")
print(f"Movies: {n_movies}")
print(f"Ratings: {n_ratings}")
print(f"Sparsity: {sparsity:.1%}")
print(f"Mean rating: {ratings['rating'].mean():.2f}")
print(f"Date range: {ratings['datetime'].min()} to {ratings['datetime'].max()}")

per_user = ratings.groupby("user").size()
per_movie = ratings.groupby("movie_id").size()
print("\nRatings per user:\n", per_user.describe())
print("\nRatings per movie:\n", per_movie.describe())
print(f"\nMovies with fewer than 5 ratings: {(per_movie < 5).sum()}")

# --- Plots ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

ratings["rating"].value_counts().sort_index().plot.bar(ax=axes[0], title="Rating distribution")
axes[0].set_xlabel("Rating")

per_user.sort_values(ascending=False).reset_index(drop=True).plot(ax=axes[1], title="Ratings per user")
axes[1].set_xlabel("User rank")

per_movie.sort_values(ascending=False).reset_index(drop=True).plot(ax=axes[2], title="Ratings per movie (long tail)")
axes[2].set_xlabel("Movie rank")

plt.tight_layout()
plt.savefig("screenshots/eda.png", dpi=120)
plt.show()