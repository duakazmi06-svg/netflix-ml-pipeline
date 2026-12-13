"""Tests for stage 4 (evaluate)."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.evaluate import evaluate


def test_evaluate_returns_metrics_and_predictions():
    X = pd.DataFrame({"a": range(10)})
    y = pd.Series([0] * 7 + [1] * 3)
    model = Pipeline([("model", DummyClassifier(strategy="most_frequent"))]).fit(X, y)
    res = evaluate(model, X, y)
    assert res["accuracy"] == 0.7 and res["f1"] == 0.0
    assert len(res["pred"]) == len(y) and set(np.unique(res["pred"])) == {0}
