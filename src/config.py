"""Shared settings for the whole team: the contract for Project 2.

Everyone imports from here, so the target, the features and the random seed
are the same in every stage. Change something here only after telling the group.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "titles_clean.csv"   # output of Project 1
SPLIT_DIR = PROJECT_ROOT / "data" / "split"
MODEL_PATH = PROJECT_ROOT / "models" / "best_pipeline.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Reproducibility: one seed for the split, the CV folds and every model.
RANDOM_STATE = 42
TEST_SIZE = 0.20          # 20% held out, used once at the very end
CV_FOLDS = 5

# ---------------------------------------------------------------- the problem
# Binary classification: is this Netflix title highly rated?
TARGET = "is_high_rated"
HIGH_RATING = 8.0         # vote_average >= 8.0 counts as "high"
MIN_VOTES = 20            # ratings from fewer votes are too noisy to trust

# Never use these as features: the target is built from them (data leakage).
LEAKAGE_COLUMNS = ["vote_average", "rating_tier"]

# ---------------------------------------------------------------- the features
NUMERIC_FEATURES = ["runtime", "release_year", "log_vote_count", "log_popularity"]
CATEGORICAL_FEATURES = ["media_type", "original_language", "main_country"]

# One 0/1 column per TMDB genre (a title can have several).
GENRES = [
    "Action", "Action & Adventure", "Adventure", "Animation", "Comedy", "Crime",
    "Documentary", "Drama", "Family", "Fantasy", "History", "Horror", "Kids",
    "Music", "Mystery", "Reality", "Romance", "Science Fiction", "Sci-Fi & Fantasy",
    "Thriller", "War & Politics",
]


def genre_column(genre: str) -> str:
    """'Sci-Fi & Fantasy' -> 'genre_sci_fi_fantasy'."""
    slug = "".join(c if c.isalnum() else "_" for c in genre.lower())
    return "genre_" + "_".join(part for part in slug.split("_") if part)


GENRE_FEATURES = [genre_column(g) for g in GENRES]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + GENRE_FEATURES
