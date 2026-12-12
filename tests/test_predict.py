"""Tests for stage 5 (predict). Uses a tiny pipeline fitted here, so the test
does not depend on the real saved model existing yet."""
import joblib
import numpy as np
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.config import ALL_FEATURES
from src.dataset import load_split
from src.predict import make_row, predict_one


def test_make_row_has_training_columns():
    row = make_row("movie", "en", "US", 120, 2024, 900, 45, ["Action", "Thriller"])
    assert list(row.columns) == ALL_FEATURES and len(row) == 1
    assert row.loc[0, "genre_action"] == 1 and row.loc[0, "genre_drama"] == 0
    assert row.loc[0, "log_vote_count"] == pytest.approx(np.log1p(900))


def test_missing_runtime_is_allowed():
    row = make_row("tv", "ko", "KR", None, 2025, 300, 25, ["Drama"])
    assert np.isnan(row.loc[0, "runtime"])        # the pipeline's imputer fills it


def test_unknown_genre_is_rejected():
    with pytest.raises(ValueError):
        make_row("movie", "en", "US", 90, 2020, 10, 1, ["Cooking"])


def test_saved_pipeline_reloads_and_predicts(tmp_path):
    X_train, _, y_train, _ = load_split()
    pipe = Pipeline([("pass", ColumnTransformer([], remainder="passthrough")),
                     ("model", DummyClassifier(strategy="prior"))])
    pipe.fit(X_train.select_dtypes("number"), y_train)
    path = tmp_path / "pipe.joblib"
    joblib.dump(pipe, path)
    reloaded = joblib.load(path)
    row = make_row("tv", "ko", "KR", 60, 2025, 300, 25, ["Drama"]).select_dtypes("number")
    label, prob = predict_one(reloaded, row)
    assert label in (0, 1) and 0 <= prob <= 1
