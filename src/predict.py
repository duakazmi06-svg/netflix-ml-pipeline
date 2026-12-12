"""Stage 5: reload the saved Pipeline with joblib and predict a NEW title.

Because the whole Pipeline was saved (preprocessing + model), a new title only
needs the raw feature values: imputing, scaling and one-hot encoding happen
inside, exactly as they did during training.

Usage (defaults describe an example Korean drama series):
    python -m src.predict
    python -m src.predict --media-type movie --language en --country US \
        --runtime 120 --year 2024 --votes 900 --popularity 45 --genres "Action,Thriller"
"""
from __future__ import annotations

import argparse

import joblib
import numpy as np
import pandas as pd

from src.config import ALL_FEATURES, GENRES, MODEL_PATH, genre_column


def make_row(media_type: str, language: str, country: str, runtime: float | None,
             year: int, votes: int, popularity: float, genres: list[str]) -> pd.DataFrame:
    """Build one row with exactly the columns the pipeline was trained on."""
    unknown = [g for g in genres if g not in GENRES]
    if unknown:
        raise ValueError(f"unknown genre(s) {unknown}; choose from {GENRES}")
    row = {
        "runtime": np.nan if runtime is None else runtime,
        "release_year": year,
        "log_vote_count": np.log1p(votes),
        "log_popularity": np.log1p(popularity),
        "media_type": media_type,
        "original_language": language,
        "main_country": country,
    }
    row.update({genre_column(g): int(g in genres) for g in GENRES})
    return pd.DataFrame([row])[ALL_FEATURES]


def predict_one(model, row: pd.DataFrame) -> tuple[int, float]:
    label = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0, 1])
    return label, probability


def main() -> None:
    p = argparse.ArgumentParser(description="Predict if a Netflix title is highly rated.")
    p.add_argument("--media-type", default="tv", choices=["movie", "tv"])
    p.add_argument("--language", default="ko")
    p.add_argument("--country", default="KR")
    p.add_argument("--runtime", type=float, default=60)
    p.add_argument("--year", type=int, default=2025)
    p.add_argument("--votes", type=int, default=300)
    p.add_argument("--popularity", type=float, default=25)
    p.add_argument("--genres", default="Drama,Romance", help="comma-separated TMDB genres")
    a = p.parse_args()

    model = joblib.load(MODEL_PATH)
    genres = [g.strip() for g in a.genres.split(",") if g.strip()]
    row = make_row(a.media_type, a.language, a.country, a.runtime, a.year,
                   a.votes, a.popularity, genres)
    label, prob = predict_one(model, row)

    print(f"Loaded pipeline: {MODEL_PATH.name} ({type(model.named_steps['model']).__name__})")
    print(f"Input: {a.media_type}, {a.language}/{a.country}, {a.year}, "
          f"{a.runtime} min, {a.votes} votes, genres {genres}")
    print(f"Prediction: {'HIGHLY RATED' if label else 'not highly rated'} "
          f"(probability of high rating: {prob:.0%})")


if __name__ == "__main__":
    main()
