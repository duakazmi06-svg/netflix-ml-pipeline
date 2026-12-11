"""Tests for stage 1 (dataset, target, split, baseline)."""
import pandas as pd
import pytest

from src import dataset as ds
from src.config import ALL_FEATURES, LEAKAGE_COLUMNS, MIN_VOTES, TARGET, genre_column


@pytest.fixture(scope="module")
def data():
    X, y = ds.make_dataset()
    return X, y, ds.split(X, y)


def test_target_is_binary_and_imbalanced(data):
    _, y, _ = data
    assert set(y.unique()) == {0, 1}
    assert 0.1 < y.mean() < 0.4            # about 21% "high"


def test_no_leakage_columns_in_features(data):
    X, _, _ = data
    assert list(X.columns) == ALL_FEATURES
    assert not set(LEAKAGE_COLUMNS) & set(X.columns)


def test_low_vote_titles_are_dropped():
    df = pd.DataFrame({"vote_average": [9.0, 9.0, None], "vote_count": [MIN_VOTES, 3, 500]})
    out = ds.build_target(df)
    assert len(out) == 1 and out[TARGET].tolist() == [1]


def test_split_is_stratified_and_repeatable(data):
    X, y, (X_tr, X_te, y_tr, y_te) = data
    assert len(X_te) == round(len(X) * 0.2) or abs(len(X_te) - len(X) * 0.2) <= 1
    assert abs(y_tr.mean() - y_te.mean()) < 0.01            # same class share
    X_tr2, _, _, _ = ds.split(X, y)
    assert X_tr.index.equals(X_tr2.index)                    # same rows every run
    assert not set(X_tr.index) & set(X_te.index)             # no overlap


def test_genre_flags():
    assert genre_column("Sci-Fi & Fantasy") == "genre_sci_fi_fantasy"
    df = pd.DataFrame({"runtime": [100], "release_year": [2020], "vote_count": [50],
                       "popularity": [5.0], "media_type": ["movie"],
                       "original_language": ["en"], "countries": ["US|GB"],
                       "genres": ["Drama|Crime"]})
    X = ds.build_features(df)
    assert X.loc[0, "genre_drama"] == 1 and X.loc[0, "genre_comedy"] == 0
    assert X.loc[0, "main_country"] == "US"


def test_baseline_has_zero_f1(data):
    _, _, (X_tr, _, y_tr, _) = data
    b = ds.baseline_scores(X_tr, y_tr)
    assert b["f1"] == 0.0 and b["accuracy"] > 0.75   # high accuracy, finds nothing


def test_saved_split_roundtrip(tmp_path, data):
    _, _, (X_tr, X_te, y_tr, y_te) = data
    ds.save_split(X_tr, X_te, y_tr, y_te, out_dir=tmp_path)
    a, b, c, d = ds.load_split(out_dir=tmp_path)
    assert a.shape == X_tr.shape and b.shape == X_te.shape
    assert c.tolist() == y_tr.tolist() and d.tolist() == y_te.tolist()
