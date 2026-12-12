"""Leakage test: the scaler and imputer must learn only from the training rows."""
import numpy as np
import pytest

from src.config import NUMERIC_FEATURES
from src.dataset import make_dataset, split
from src.preprocess import build_preprocessor


@pytest.fixture(scope="module")
def train_test():
    X, y = make_dataset()
    X_train, X_test, _, _ = split(X, y)
    return X_train, X_test


def test_scaler_uses_train_only(train_test):
    X_train, _ = train_test
    pre = build_preprocessor().fit(X_train)
    scaler = pre.named_transformers_["num"].named_steps["scale"]

    # Expected: fill missing values with the TRAIN median, then take the mean.
    num = X_train[NUMERIC_FEATURES]
    expected_mean = num.fillna(num.median()).mean().to_numpy()
    np.testing.assert_allclose(scaler.mean_, expected_mean)


def test_imputer_uses_train_medians(train_test):
    X_train, _ = train_test
    pre = build_preprocessor().fit(X_train)
    imputer = pre.named_transformers_["num"].named_steps["impute"]

    np.testing.assert_allclose(
        imputer.statistics_,
        X_train[NUMERIC_FEATURES].median().to_numpy(),
    )