"""The "Predict" tab (Person 4). Paste-in tab for the Streamlit app.

In Project 1's app (the file that already uses st.tabs), add:

    from src.predict_tab import render_predict_tab
    tab_predict = st.tabs([..., "Predict"])[-1]     # one more tab in the list
    with tab_predict:
        render_predict_tab()

It loads the saved Pipeline, so a visitor only types raw values; imputing,
scaling and one-hot encoding happen inside the model, as in training.
"""
from __future__ import annotations

import joblib
import pandas as pd
import streamlit as st

from src.config import GENRES, MODEL_PATH, SPLIT_DIR
from src.predict import make_row, predict_one


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_options() -> dict:
    """Dropdown choices, taken from the training rows (the values the model knows)."""
    train = pd.read_csv(SPLIT_DIR / "train.csv")
    return {
        "languages": train["original_language"].value_counts().index.tolist(),
        "countries": train["main_country"].value_counts().index.tolist(),
    }


def render_predict_tab() -> None:
    st.subheader("Will this title be highly rated?")
    st.caption("Enter a title's details. The saved model predicts whether its "
               "TMDB rating is 8.0 or higher.")

    if not MODEL_PATH.exists():
        st.error("No saved model found. Run `python -m src.train` first.")
        return

    model, opts = load_model(), load_options()

    c1, c2, c3 = st.columns(3)
    media_type = c1.selectbox("Type", ["movie", "tv"])
    language = c2.selectbox("Original language", opts["languages"])
    country = c3.selectbox("Main country", opts["countries"])

    c4, c5 = st.columns(2)
    year = c4.number_input("Release year", 1950, 2030, 2024, step=1)
    unknown_runtime = c5.checkbox("Runtime unknown")
    runtime = None if unknown_runtime else c5.number_input(
        "Runtime (minutes)", 1, 400, 100, step=1)

    c6, c7 = st.columns(2)
    votes = c6.number_input("Vote count", 0, 1_000_000, 500, step=50)
    popularity = c7.number_input("Popularity", 0.0, 1000.0, 20.0, step=1.0)

    genres = st.multiselect("Genres", GENRES, default=["Drama"])

    if st.button("Predict", type="primary"):
        row = make_row(media_type, language, country, runtime, int(year),
                       int(votes), float(popularity), genres)
        label, prob = predict_one(model, row)
        if label:
            st.success(f"Predicted: **highly rated** (probability {prob:.0%})")
        else:
            st.info(f"Predicted: **not highly rated** (probability of high "
                    f"rating {prob:.0%})")
        st.progress(prob)
        st.caption(f"Model: {type(model.named_steps['model']).__name__}")
