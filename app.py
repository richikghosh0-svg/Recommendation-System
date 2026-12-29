from pathlib import Path

import pandas as pd
import streamlit as st

import posters
from content_based import load_movies
from evaluate import load_ratings
from features import FeedbackStore, build_homepage, genre_table, trending
from recommender import MODEL_PATH, HybridRecommender
from theme import CSS, card_html, feedback_html, header_html, profile_html, stat_html

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    if Path(MODEL_PATH).exists():
        try:
            model = HybridRecommender.load()
            if all(hasattr(model, a) for a in ("explain", "S_sim", "recommend_for_profile")):
                return model
        except Exception:
            pass  # stale or incompatible pickle: rebuild below
    model = HybridRecommender().fit(load_ratings(), load_movies())
    model.save()
    return model


@st.cache_data
def get_ratings():
    return load_ratings()


@st.cache_data
def get_movies():
    return load_movies()


rec = get_model()
ratings = get_ratings()
movies = get_movies()
store = FeedbackStore()
genre_df = genre_table(movies, rec.movie_ids)

# Unique, readable labels (a few MovieLens titles appear twice)
title_counts = pd.Series(rec.titles).value_counts().to_dict()
id_to_label = {}
for mid, title in zip(rec.movie_ids, rec.titles):
    id_to_label[int(mid)] = title if title_counts[title] == 1 else f"{title} [#{mid}]"
labels = {v: k for k, v in id_to_label.items()}
all_labels = sorted(labels)

genre_names = [g for g in genre_df.columns if g != "unknown"]
genre_label = {}
for mid, row in genre_df.iterrows():
    tags = [g for g in genre_names if row[g] > 0][:2]
    genre_label[int(mid)] = " / ".join(tags)


def title_of(mid):
    return rec.titles[rec.m_idx[mid]]


# ---------------------------------------------------------------- helpers
def rate(profile, movie_id, action):
    store.add(profile, movie_id, action)


def add_quick_picks(profile):
    for label in st.session_state.get("quick_picks", []):
        store.add(profile, labels[label], "like")
    st.session_state["quick_picks"] = []


def render_items(items, profile, key, explain_with=None, per_row=5):
    """Poster card grid; every card has like / dislike buttons that act immediately."""
    if not items:
        st.caption("Nothing to show here for the current filters.")
        return
    urls = posters.prefetch([title_of(mid) for mid, _ in items])
    for start in range(0, len(items), per_row):
        cols = st.columns(per_row)
        for col, (mid, _) in zip(cols, items[start:start + per_row]):
            with col:
                with st.container(border=True):
                    st.markdown(card_html(id_to_label[mid], genre_label.get(mid, ""),
                                          urls.get(title_of(mid))), unsafe_allow_html=True)
                    if explain_with:
                        because = rec.explain(mid, explain_with, n=1)
                        st.caption(("Because you liked " + because[0]) if because else " ")
                    b1, b2 = st.columns(2)
                    b1.button("👍", key=f"{key}_up_{mid}", on_click=rate,
                              args=(profile, mid, "like"), use_container_width=True)
                    b2.button("👎", key=f"{key}_down_{mid}", on_click=rate,
                              args=(profile, mid, "dislike"), use_container_width=True)


def model_stats():
    """Test metrics of the hybrid, read from the saved results tables."""
    for name in ("results_nn.csv", "results.csv"):
        path = Path(name)
        if path.exists():
            table = pd.read_csv(path, index_col=0)
            rows = [i for i in table.index if str(i).startswith("Hybrid")]
            if rows:
                return table.loc[rows[0]]
    return None


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### YOUR PROFILE")
    kind = st.radio("Profile type", ["Guest", "MovieLens user"])
    if kind == "Guest":
        name = st.text_input("Profile name", "guest").strip() or "guest"
        profile, base_user = f"guest:{name}", None
        display_name, role = name, "Guest mode"
    else:
        base_user = st.selectbox("User id", [int(u) for u in rec.users])
        profile = f"ml:{base_user}"
        display_name, role = f"User {base_user}", "MovieLens profile"
    st.markdown(profile_html(display_name, role), unsafe_allow_html=True)

    fb_liked, fb_disliked = store.state(profile)
    st.markdown(feedback_html(len(fb_liked), len(fb_disliked)), unsafe_allow_html=True)
    st.button("Reset my feedback", on_click=store.clear_profile, args=(profile,),
              use_container_width=True)
    st.caption("Feedback is saved to data/feedback.csv and changes your "
               "recommendations and the trending list immediately.")

    st.markdown("**Genre filters**")
    if hasattr(st, "pills"):
        chosen_genres = st.pills("Genres", genre_names, selection_mode="multi",
                                 label_visibility="collapsed") or []
    else:
        chosen_genres = st.multiselect("Genres", genre_names, label_visibility="collapsed")

events = store.events()
allowed = None
if chosen_genres:
    mask = genre_df[list(chosen_genres)].to_numpy().sum(axis=1) > 0
    allowed = {int(m) for m in genre_df.index[mask]}

st.markdown(header_html(display_name, role), unsafe_allow_html=True)

main, panel = st.columns([5.2, 1.0], gap="medium")

# ---------------------------------------------------------------- right panel
with panel:
    st.markdown('<div class="mr-panel-title">Model</div>', unsafe_allow_html=True)
    st.markdown(stat_html("Model", "Hybrid: SVD + kNN + popularity"), unsafe_allow_html=True)
    stats = model_stats()
    if stats is not None:
        st.markdown(stat_html("Precision@10 (test)", f"{stats['precision@10']:.4f}"), unsafe_allow_html=True)
        st.markdown(stat_html("NDCG@10 (test)", f"{stats['ndcg@10']:.4f}"), unsafe_allow_html=True)
        st.markdown(stat_html("Coverage", f"{stats['coverage']:.4f}"), unsafe_allow_html=True)
    n_ev = len(events)
    st.markdown(stat_html("Live feedback loop", f"Active · {n_ev} event{'' if n_ev == 1 else 's'}"),
                unsafe_allow_html=True)

# ---------------------------------------------------------------- main area
with main:
    tab_home, tab_trend, tab_search, tab_about = st.tabs(
        ["Home", "Trending", "Search & similar", "About"]
    )

    with tab_home:
        if base_user is None and not fb_liked:
            with st.container(border=True):
                st.markdown("**New here?** Pick a few movies you like, or tap 👍 on anything below.")
                st.multiselect("Quick start: movies you like", all_labels, key="quick_picks",
                               max_selections=5)
                st.button("Add my picks", on_click=add_quick_picks, args=(profile,))

        sections, taste = build_homepage(rec, ratings, events, genre_df, fb_liked, fb_disliked,
                                         base_user=base_user, genres=tuple(chosen_genres))
        for i, section in enumerate(sections):
            st.subheader(section["title"])
            render_items(section["items"], profile, key=f"home{i}",
                         explain_with=taste if section["explain"] else None)

    with tab_trend:
        half_life = st.slider("How fast old activity fades (half-life, days)", 7, 90, 30)
        trend = trending(rec, ratings, events, k=10, half_life_days=half_life,
                         exclude=set(fb_disliked), only=allowed)
        st.caption("Recent volume, weighted by a smoothed average rating. "
                   "Your 👍 and 👎 clicks count as live ratings.")
        render_items([(m, t) for m, t, _ in trend], profile, key="trend")

    with tab_search:
        query = st.text_input("Search the catalogue", placeholder="Type part of a title, e.g. toy story")
        matches = [l for l in all_labels if query.lower() in l.lower()] if query else all_labels
        if not matches:
            st.warning("No titles match that search.")
        else:
            default = matches.index("Toy Story (1995)") if "Toy Story (1995)" in matches else 0
            movie = st.selectbox("Choose a movie", matches[:300], index=min(default, len(matches[:300]) - 1))
            similar = [(m, t) for m, t, _ in rec.similar_movies(labels[movie], k=10)]
            st.subheader(f"Similar to {movie}")
            render_items(similar, profile, key="similar")

    with tab_about:
        st.subheader("How it works")
        st.markdown(
            "- **Model:** hybrid of SVD (k=30), item-kNN on raw ratings and popularity.\n"
            "- **Live feedback:** 👍 counts as a rating of 5. 👎 hides the movie and pushes "
            "down its neighbours. No retraining: the profile is re-scored instantly.\n"
            "- **Homepage:** top picks, 'because you liked' rows, your favourite genre and trending.\n"
            "- **Trending:** exponentially decayed volume times a smoothed average rating.\n"
            "- **Evaluation:** time-based split, relevant = rating of 4 or higher."
        )
        results_path = Path("results_nn.csv")
        if not results_path.exists():
            results_path = Path("results.csv")
        if results_path.exists():
            st.subheader("Test results")
            st.dataframe(pd.read_csv(results_path, index_col=0))
        eda_path = Path("screenshots") / "eda.png"
        if eda_path.exists():
            st.subheader("Dataset exploration")
            st.image(str(eda_path))
        st.caption("Movie posters, when shown, come from TMDB. This product uses the TMDB API "
                   "but is not endorsed or certified by TMDB. Data: MovieLens 100K (GroupLens).")