# Movie Recommendation System

A hybrid movie recommender on MovieLens 100K, evaluated with ranking metrics against a popularity baseline, and served through a Streamlit app with live feedback, a personalized homepage and trending content. A deep learning model (NeuMF) was built and evaluated as well.

![Personalized homepage](screenshots/home.png)

## Features

| Feature | What it does |
|---|---|
| Hybrid model | Blends SVD, item-kNN and popularity scores, with weights tuned on a validation split |
| Real-time feedback | 👍 / 👎 on any movie updates the recommendations on the next click, with no retraining. Feedback is stored in `data/feedback.csv` |
| Personalized homepage | Top picks, "Because you liked X" rows, your favourite genre and trending, for guests (cold start) and MovieLens users |
| Trending | Recent activity with exponential decay, multiplied by a smoothed average rating. Live feedback counts as ratings |
| Deep learning engine | NeuMF trained with a ranking loss. Evaluated, and not shipped because it did not beat SVD (see findings) |

![Trending](screenshots/trending.png)

## Problem and metrics

- **Task:** top-10 movie recommendation.
- **Relevant item:** a movie the user rated 4 or higher.
- **Metrics:** Precision@10, Recall@10, NDCG@10, and catalogue coverage.
- **Split:** time-based. Each user's most recent 20% of ratings are held out as the test set, so the model predicts the future from the past. Similarity matrices and popularity are computed on training data only.
- **Tuning:** SVD size, neural-network epochs and blend weights were chosen on a validation split carved out of the training data. The test set was scored once at the end.

## Results (test set, 907 users)

| Model | Precision@10 | Recall@10 | NDCG@10 | Coverage |
|---|---|---|---|---|
| Most rated (baseline) | 0.0785 | 0.0810 | 0.0993 | 4.3% |
| Content-based (genres) | 0.0256 | 0.0250 | 0.0348 | 27.5% |
| Item-kNN, mean-centered | 0.0911 | 0.0907 | 0.1192 | 49.1% |
| Item-kNN, raw ratings | 0.1293 | 0.1509 | 0.1743 | 25.9% |
| NeuMF (40 epochs) | 0.1184 | 0.1441 | 0.1608 | 37.0% |
| SVD (k=30) | 0.1394 | 0.1664 | 0.1896 | 26.6% |
| **Hybrid (SVD + kNN + popularity)** | **0.1415** | 0.1639 | **0.1930** | 24.4% |
| Hybrid + NeuMF | 0.1399 | 0.1630 | 0.1922 | 25.1% |

The content-based, kNN and earlier SVD sweeps come from exploratory runs on the same split, before the validation step, so they are indicative rather than tuned. The SVD, NeuMF and hybrid rows come from `hybrid.py` and `neural_model.py` and are saved in `results.csv` and `results_nn.csv`.

## Key findings

- **Popularity is a strong baseline.** Ratings follow a long tail and mostly reflect what people actually watch, so "most rated" is hard to beat. The hybrid improves NDCG@10 by about 94% over it.
- **Genres alone were weak.** The genre-only model scored about a third of the baseline and received a weight of zero in the final hybrid.
- **Raw ratings beat mean-centered ratings for ranking.** Centering suits rating prediction, but for top-N ranking the raw matrix also encodes who watched what, which carries the strongest signal.
- **SVD overfits quickly on sparse data.** In an earlier sweep on the test split, accuracy peaked around k=20 and fell by k=100, while coverage kept rising (an accuracy and diversity trade-off). The final k=30 was chosen on validation, where results across k were nearly flat.
- **The hybrid gain over SVD is small.** About 1.8% NDCG on the test set (6% on validation, where the weights were tuned). With 907 users this is probably within noise, and I did not run a significance test.
- **Deep learning did not help at this scale.** NeuMF reached NDCG@10 of 0.161: 62% above popularity, but 15% below SVD. Training loss fell from 0.275 to 0.071 while validation NDCG plateaued after about 40 epochs, which is overfitting. Adding it to the hybrid changed nothing (0.1922 vs 0.1930, on validation 0.1703 vs 0.1707). With about 80,000 training interactions, matrix factorization is the better fit, so NeuMF is not used in the app. A single seed was run, and deep models vary between runs.

## How it works

- **Item-kNN:** cosine similarity between movie columns of the raw user-item matrix, keeping each movie's 50 nearest neighbours.
- **SVD:** truncated SVD (k=30) of the user-item matrix, reconstructing a score for every user-movie pair.
- **Hybrid:** per-user z-scored scores combined as `0.5 * SVD + 1.0 * kNN + 0.5 * popularity`.
- **Cold start:** a new user picks a few movies they like. Those count as ratings of 5 and are scored with the same hybrid.
- **Live feedback:** 👍 counts as a rating of 5. 👎 hides the movie and pushes down movies that are item-kNN neighbours of it.
- **Trending:** each rating is weighted by `0.5 ** (age / half_life)`, so recent activity counts more, and the decayed volume is multiplied by a Bayesian-average rating so that a burst of low ratings does not trend. The half-life is adjustable in the app.
- **Similar movies:** uses a separate similarity (mean-centered, shrunk for pairs with few shared raters, blended 70/30 with genre similarity), because raw-rating similarity makes blockbusters look similar to everything.
- **Explanations:** "Because you liked X" shows the liked movies that are item-kNN neighbours of the recommendation. It approximates the hybrid score, and results ranked mainly by SVD or popularity may show no explanation.
- **NeuMF:** a GMF branch (element-wise product of user and movie embeddings) and an MLP branch (64 → 32 units, dropout 0.2), trained with BPR loss and uniform negative sampling.

## Project structure

```
recommendation-system/
├── data/ml-100k/          # MovieLens 100K (u.data, u.item, ...)
├── models/                # saved model (created by recommender.py or the app)
├── screenshots/           # eda.png and app screenshots
├── metrics.py             # Precision@k, Recall@k, NDCG@k, coverage
├── explore.py             # data download and exploration
├── evaluate.py            # time-based split, evaluation, popularity baselines
├── content_based.py       # genre-based model
├── collaborative.py       # item-kNN (centered and raw)
├── svd_model.py           # SVD with different k
├── hybrid.py              # validation tuning, final hybrid, results.csv
├── neural_model.py        # NeuMF experiment, results_nn.csv
├── recommender.py         # HybridRecommender class used by the app
├── features.py            # feedback store, trending, homepage builder
├── app.py                 # Streamlit interface
├── test_app.py            # automated check of feedback, homepage and trending
├── results.csv, results_nn.csv
├── requirements.txt
└── README.md
```

## Run it

```bash
python -m venv venv
venv\Scripts\activate          # Windows; use: source venv/bin/activate on Mac/Linux
pip install -r requirements.txt
```

Download MovieLens 100K from https://files.grouplens.org/datasets/movielens/ml-100k.zip and extract it so that `data/ml-100k/u.data` exists (check that there is no doubled `ml-100k/ml-100k` folder).

```bash
python explore.py       # dataset statistics and screenshots/eda.png
python evaluate.py      # popularity baselines
python hybrid.py        # tune, evaluate, write results.csv
python recommender.py   # fit and save models/hybrid.joblib
streamlit run app.py    # launch the app
python test_app.py      # headless check of feedback, homepage and trending
```

The neural experiment needs PyTorch (`pip install torch`), which the app itself does not:

```bash
python neural_model.py  # about 5 minutes on CPU; writes results_nn.csv
```

If `models/hybrid.joblib` is missing or outdated, the app rebuilds it on first launch in a few seconds.

## Limitations and next steps

- One time-based split and 907 evaluated users: no confidence intervals or significance tests. A paired bootstrap over users would show whether the hybrid really beats SVD, and the neural result should be repeated over several seeds.
- Trending is recency-weighted popularity, not true momentum (it does not compare this period against the previous one). MovieLens 100K also only spans 1997 to 1998, so trending is relative to the end of that window, while live clicks use the real clock.
- Feedback adjusts one profile at scoring time. It is not yet used to retrain the model, which could be done periodically from `feedback.csv`. On a hosted Space the file is reset when the Space restarts.
- The new-user profile averages all picks into one taste, so mixed tastes (for example a cartoon plus two thrillers) are dominated by the more popular picks. Scoring each pick separately and interleaving the results would help.
- The SVD treats missing ratings as zeros, which suits ranking but is not a rating predictor.
- Possible extensions: richer content features (tags, plot text), popularity-aware negative sampling for the neural model, and diversity-aware re-ranking.

## Data

MovieLens 100K from GroupLens Research (University of Minnesota). Please follow their usage terms and cite the dataset if you publish results."# Recommendation-System" 
