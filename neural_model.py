"""Deep learning recommender (NeuMF) trained with a ranking loss.

Run:  python neural_model.py

Protocol (same as hybrid.py):
  1. tune the number of epochs on a validation split carved out of the training data
  2. tune the hybrid blend weights (now including the neural scores) on validation
  3. retrain on the full training data and score the test set once
"""
import itertools
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import normalize

from content_based import GENRES, load_movies
from evaluate import evaluate, load_ratings, make_most_rated, time_split
from hybrid import (all_components, blend, build_matrix, recommender_from_scores,
                    svd_scores, zscore)

SEED = 42          # deep models are noisy: rerun with another seed to see the variance
K_SVD = 30         # chosen on validation in hybrid.py
DIM = 32
MAX_EPOCHS = 60
EVAL_EVERY = 5

torch.set_num_threads(max(1, torch.get_num_threads()))


# ---------------------------------------------------------------- model
class NeuMF(nn.Module):
    """Neural Matrix Factorization: a GMF branch (element-wise product of embeddings)
    and an MLP branch (concatenated embeddings), merged into one score, plus an item bias."""

    def __init__(self, n_users, n_items, dim=DIM, hidden=(64, 32), dropout=0.2):
        super().__init__()
        self.gmf_user = nn.Embedding(n_users, dim)
        self.gmf_item = nn.Embedding(n_items, dim)
        self.mlp_user = nn.Embedding(n_users, dim)
        self.mlp_item = nn.Embedding(n_items, dim)
        layers, size = [], 2 * dim
        for h in hidden:
            layers += [nn.Linear(size, h), nn.ReLU(), nn.Dropout(dropout)]
            size = h
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(dim + size, 1)
        self.item_bias = nn.Embedding(n_items, 1)
        for emb in (self.gmf_user, self.gmf_item, self.mlp_user, self.mlp_item):
            nn.init.normal_(emb.weight, std=0.05)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, users, items):
        gmf = self.gmf_user(users) * self.gmf_item(items)
        mlp = self.mlp(torch.cat([self.mlp_user(users), self.mlp_item(items)], dim=1))
        score = self.out(torch.cat([gmf, mlp], dim=1)).squeeze(1)
        return score + self.item_bias(items).squeeze(1)


@torch.no_grad()
def score_matrix(model, n_users, n_items):
    """Score every user-movie pair -> (users x movies) array."""
    model.eval()
    items = torch.arange(n_items)
    out = np.zeros((n_users, n_items), dtype=np.float32)
    for u in range(n_users):
        out[u] = model(torch.full((n_items,), u, dtype=torch.long), items).numpy()
    return out


def train_neumf(R, epochs, on_epoch=None, dim=DIM, lr=2e-3, weight_decay=1e-5,
                batch_size=1024, seed=SEED):
    """BPR training: for each rated (user, movie) pair, a random unrated movie is
    sampled as a negative, and the model learns to score the rated one higher."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n_users, n_items = R.shape
    seen = R > 0
    pos_u, pos_i = np.nonzero(seen)

    model = NeuMF(n_users, n_items, dim=dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    for epoch in range(1, epochs + 1):
        model.train()
        neg_i = rng.integers(0, n_items, size=len(pos_u))
        for _ in range(5):  # resample negatives that the user actually rated
            clash = seen[pos_u, neg_i]
            if not clash.any():
                break
            neg_i[clash] = rng.integers(0, n_items, size=int(clash.sum()))
        order = rng.permutation(len(pos_u))

        total = 0.0
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            u = torch.from_numpy(pos_u[idx]).long()
            ip = torch.from_numpy(pos_i[idx]).long()
            ineg = torch.from_numpy(neg_i[idx]).long()
            loss = -F.logsigmoid(model(u, ip) - model(u, ineg)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        if on_epoch is not None:
            on_epoch(epoch, total / len(order), model)
    return model


# ---------------------------------------------------------------- experiment
def main():
    t_start = time.time()
    ratings = load_ratings()
    users = np.sort(ratings["user"].unique())
    movies = np.sort(ratings["movie_id"].unique())
    n_movies = len(movies)
    movie_df = load_movies().set_index("movie_id").loc[movies]
    X = normalize(movie_df[GENRES].to_numpy(dtype=float))

    train, test = time_split(ratings)      # test is touched only at the end
    train_sub, val = time_split(train)     # tuning happens here
    print(f"train {len(train)}  test {len(test)}  (val split: {len(train_sub)}/{len(val)})")

    # ---- 1) choose the number of epochs on validation
    R_sub = build_matrix(train_sub, users, movies)
    history, val_scores = [], {}

    def on_epoch(epoch, loss, model):
        if epoch % EVAL_EVERY == 0:
            S = score_matrix(model, len(users), n_movies)
            ndcg = evaluate(recommender_from_scores(S, users, movies),
                            train_sub, val, n_movies)["ndcg@10"]
            history.append((epoch, loss, ndcg))
            val_scores[epoch] = S
            print(f"  epoch {epoch:3d}  train loss {loss:.4f}  val NDCG@10 {ndcg:.4f}")

    print("Tuning epochs on validation...")
    train_neumf(R_sub, MAX_EPOCHS, on_epoch)
    best_epoch, _, best_val = max(history, key=lambda h: h[2])
    print(f"chosen epochs: {best_epoch} (val NDCG {best_val:.4f})")

    # ---- 2) tune blend weights on validation (neural weight 0 = the old hybrid)
    comps = all_components(train_sub, users, movies, X, K_SVD)
    comps["nn"] = zscore(val_scores[best_epoch])
    best = {"nn": (None, -1.0), "no_nn": (None, -1.0)}
    for ws in itertools.product([0, 0.5, 1], repeat=4):
        if sum(ws) == 0:
            continue
        w = dict(zip(["svd", "knn", "pop", "nn"], ws))
        score = evaluate(recommender_from_scores(blend(comps, w), users, movies),
                         train_sub, val, n_movies)["ndcg@10"]
        key = "nn" if w["nn"] > 0 else "no_nn"
        if score > best[key][1]:
            best[key] = (w, score)
    print("best weights without NN:", best["no_nn"][0], f"(val {best['no_nn'][1]:.4f})")
    print("best weights with NN:   ", best["nn"][0], f"(val {best['nn'][1]:.4f})")

    # ---- 3) retrain on the full training data and score the test set once
    print("Retraining on the full training set...")
    R_full = build_matrix(train, users, movies)
    model = train_neumf(R_full, best_epoch)
    nn_scores = score_matrix(model, len(users), n_movies)

    comps = all_components(train, users, movies, X, K_SVD)
    comps["nn"] = zscore(nn_scores)
    svd_only = zscore(svd_scores(R_full, K_SVD))

    def run(S):
        return evaluate(recommender_from_scores(S, users, movies), train, test, n_movies)

    results = {
        "Most rated": evaluate(make_most_rated(train), train, test, n_movies),
        f"SVD (k={K_SVD})": run(svd_only),
        f"NeuMF ({best_epoch} epochs)": run(nn_scores),
        "Hybrid (no NN)": run(blend(comps, best["no_nn"][0])),
        "Hybrid + NeuMF": run(blend(comps, best["nn"][0])),
    }
    table = pd.DataFrame(results).T.round(4)
    print(table)
    table.to_csv("results_nn.csv")
    np.save("nn_scores.npy", nn_scores)
    print(f"seed {SEED}, finished in {time.time() - t_start:.0f}s. "
          "Saved results_nn.csv and nn_scores.npy")


if __name__ == "__main__":
    main()
