"""Stage 1: build the modelling dataset, split it, and measure the baseline.

Steps, in this order:
  1. load Project 1's cleaned titles
  2. build the target (is_high_rated) and drop titles with too few votes
  3. build the features (no leakage columns)
  4. split off the TEST set first: stratified, fixed random_state
  5. baseline: a DummyClassifier scored with cross-validation on TRAIN only

Usage:
    python -m src.dataset
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from src.config import (
    ALL_FEATURES, CV_FOLDS, DATA_PATH, GENRES, HIGH_RATING, LEAKAGE_COLUMNS,
    MIN_VOTES, RANDOM_STATE, SPLIT_DIR, TARGET, TEST_SIZE, genre_column,
)


def load_titles(path=DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def build_target(df: pd.DataFrame) -> pd.DataFrame:
    """Keep titles with a trustworthy rating and add the 0/1 target."""
    df = df[df["vote_average"].notna() & (df["vote_count"] >= MIN_VOTES)].copy()
    df[TARGET] = (df["vote_average"] >= HIGH_RATING).astype(int)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the cleaned columns into model inputs. No fitting happens here
    (nothing is learned from the data), so doing it before the split cannot leak."""
    out = pd.DataFrame(index=df.index)
    out["runtime"] = df["runtime"]                       # may be missing: imputed later
    out["release_year"] = df["release_year"]
    # Counts are heavily skewed (a few titles have huge numbers), so use log1p.
    out["log_vote_count"] = np.log1p(df["vote_count"])
    out["log_popularity"] = np.log1p(df["popularity"])

    out["media_type"] = df["media_type"]
    out["original_language"] = df["original_language"]
    # countries is "US|GB": keep the first (main) production country.
    out["main_country"] = df["countries"].fillna("Unknown").str.split("|").str[0]

    genres = df["genres"].fillna("").str.split("|")
    for g in GENRES:
        out[genre_column(g)] = genres.apply(lambda gs, g=g: int(g in gs))
    return out[ALL_FEATURES]


def make_dataset(path=DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    df = build_target(load_titles(path))
    X = build_features(df)
    y = df[TARGET]
    assert not set(LEAKAGE_COLUMNS) & set(X.columns), "leakage column in features"
    return X, y


def split(X: pd.DataFrame, y: pd.Series):
    """Split off the test set FIRST. stratify=y keeps the ~21% 'high' share
    the same in train and test; random_state makes the split repeatable."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                            random_state=RANDOM_STATE)


def class_balance(y: pd.Series) -> pd.DataFrame:
    counts = y.value_counts().sort_index()
    return pd.DataFrame({"count": counts, "share": (counts / counts.sum()).round(3)})


def baseline_scores(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """A model that always predicts the majority class ('not high').
    Scored with CV on the training set only: the test set stays untouched."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    res = cross_validate(DummyClassifier(strategy="most_frequent"), X_train, y_train,
                         cv=cv, scoring=["accuracy", "f1"])
    return {"accuracy": round(res["test_accuracy"].mean(), 3),
            "f1": round(res["test_f1"].mean(), 3)}


def save_split(X_train, X_test, y_train, y_test, out_dir=SPLIT_DIR) -> None:
    """Save the split so every teammate trains and tests on exactly the same rows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{TARGET: y_train}).to_csv(out_dir / "train.csv", index=False)
    X_test.assign(**{TARGET: y_test}).to_csv(out_dir / "test.csv", index=False)


def load_split(out_dir=SPLIT_DIR):
    """X_train, X_test, y_train, y_test, as saved by save_split."""
    train, test = pd.read_csv(out_dir / "train.csv"), pd.read_csv(out_dir / "test.csv")
    return (train.drop(columns=TARGET), test.drop(columns=TARGET),
            train[TARGET], test[TARGET])


def main() -> None:
    raw = load_titles()
    X, y = make_dataset()
    X_train, X_test, y_train, y_test = split(X, y)
    save_split(X_train, X_test, y_train, y_test)

    print(f"Titles loaded: {len(raw)} | kept (>= {MIN_VOTES} votes): {len(X)}")
    print(f"Target: {TARGET} = vote_average >= {HIGH_RATING}  (binary classification)\n")
    print("Class balance:\n" + class_balance(y).to_string() + "\n")
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows "
          f"(high share: {y_train.mean():.1%} / {y_test.mean():.1%})")
    print(f"Features: {X.shape[1]}\n")
    b = baseline_scores(X_train, y_train)
    print(f"Baseline (always 'not high', {CV_FOLDS}-fold CV on train): "
          f"accuracy {b['accuracy']}, F1 {b['f1']}")
    print(f"Split saved to {SPLIT_DIR.relative_to(SPLIT_DIR.parent.parent)}/")


if __name__ == "__main__":
    main()
