"""Stage 2: turn the raw feature columns into model-ready numbers.

Numbers: fill missing values with the median, then scale.
Categories: fill missing values with the most common value, then one-hot encode.
Genre flags: already 0/1, so they pass through unchanged.

Every step learns its numbers from the training data only, when the
Pipeline is fitted. Nothing here looks at the test set.
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, GENRE_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
        ("genre", "passthrough", GENRE_FEATURES),
    ])