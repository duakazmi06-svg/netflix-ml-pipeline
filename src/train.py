"""Stage 3: cross-validated hyperparameter search (Person 3).

What this file does, in order:
  1. load the TRAIN part of the saved split (the test set is never touched here)
  2. build one Pipeline:  preprocess -> model
  3. search over two models with GridSearchCV (5-fold, stratified, scored by F1)
  4. save every result to reports/cv_results.csv
  5. save the best Pipeline to models/best_pipeline.joblib
  6. save the key numbers to reports/train_summary.json

Why the preprocessing sits INSIDE the Pipeline: in every CV fold the imputer,
scaler and encoder learn only from that fold's training rows. Nothing leaks
from the validation rows.

Usage:
    python -m src.train
"""
from __future__ import annotations

import json
import time

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.config import CV_FOLDS, MODEL_PATH, RANDOM_STATE, REPORTS_DIR, SPLIT_DIR
from src.dataset import load_split
from src.preprocess import build_preprocessor

SCORING = "f1"   # F1 of the positive class ("high rated"): accuracy is misleading here


def make_pipeline() -> Pipeline:
    """Preprocessing + model. The model is a placeholder: the search swaps it.
    Step names matter: 'preprocess' and 'model' (predict.py reads 'model')."""
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", LogisticRegression()),
    ])


def make_param_grid() -> list[dict]:
    """Two grids in one list: the search tries both models and keeps the best.
    'model__C' means: the parameter C of the pipeline step called 'model'.
    class_weight='balanced' because only ~21% of titles are 'high rated'."""
    logistic = {
        "model": [LogisticRegression(class_weight="balanced", max_iter=2000)],
        "model__C": [0.01, 0.1, 1, 10, 100],
    }
    forest = {
        "model": [RandomForestClassifier(class_weight="balanced",
                                         random_state=RANDOM_STATE)],
        "model__n_estimators": [100, 300],
        "model__max_depth": [3, 5, 10, None],
    }
    return [logistic, forest]


def make_search(pipeline: Pipeline | None = None) -> GridSearchCV:
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    return GridSearchCV(
        estimator=pipeline or make_pipeline(),
        param_grid=make_param_grid(),
        scoring=SCORING,
        cv=cv,
        refit=True,                 # after the search, refit the best setup on ALL train rows
        return_train_score=True,    # lets us see overfitting (train score >> CV score)
        n_jobs=-1,
    )


def results_table(search: GridSearchCV) -> pd.DataFrame:
    """A short, readable version of cv_results_, best candidate first."""
    r = pd.DataFrame(search.cv_results_)
    out = pd.DataFrame({
        "rank": r["rank_test_score"],
        "model": r["param_model"].map(lambda m: type(m).__name__),
        "params": r["params"].map(
            lambda p: ", ".join(f"{k}={v}" for k, v in p.items() if k != "model")),
        "mean_cv_f1": r["mean_test_score"].round(4),
        "std_cv_f1": r["std_test_score"].round(4),
        "mean_train_f1": r["mean_train_score"].round(4),
        "mean_fit_seconds": r["mean_fit_time"].round(3),
    })
    return out.sort_values("rank").reset_index(drop=True)


def summarise(search: GridSearchCV, table: pd.DataFrame, seconds: float) -> dict:
    best_params = {k: v for k, v in search.best_params_.items() if k != "model"}
    n_candidates = len(search.cv_results_["params"])
    best_per_model = table.groupby("model")["mean_cv_f1"].max().to_dict()
    return {
        "scoring": SCORING,
        "cv_folds": CV_FOLDS,
        "random_state": RANDOM_STATE,
        "n_candidates": n_candidates,
        "total_fits": n_candidates * CV_FOLDS,       # the final refit is one more, not counted
        "best_model": type(search.best_params_["model"]).__name__,
        "best_params": best_params,
        "best_cv_f1": round(float(search.best_score_), 4),
        "best_cv_f1_per_model": best_per_model,
        "search_seconds": round(seconds, 1),
    }


def main() -> None:
    if not (SPLIT_DIR / "train.csv").exists():
        raise SystemExit("No split found. Run:  python -m src.dataset")

    # The test set is loaded by load_split() but deliberately ignored (the "_").
    X_train, _, y_train, _ = load_split()
    print(f"Training rows: {len(X_train)} | 'high' share: {y_train.mean():.1%}")

    search = make_search()
    n_candidates = sum(
        len(g.get("model__C", [None])) * len(g.get("model__n_estimators", [None]))
        * len(g.get("model__max_depth", [None])) for g in make_param_grid())
    print(f"Searching {n_candidates} settings x {CV_FOLDS} folds "
          f"= {n_candidates * CV_FOLDS} fits ...")

    start = time.time()
    search.fit(X_train, y_train)
    seconds = time.time() - start

    table = results_table(search)
    summary = summarise(search, table, seconds)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS_DIR / "cv_results.csv", index=False)
    (REPORTS_DIR / "train_summary.json").write_text(json.dumps(summary, indent=2))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(search.best_estimator_, MODEL_PATH)

    print("\nBest CV F1 for each model:")
    for name, score in summary["best_cv_f1_per_model"].items():
        print(f"  {name:<24} {score}")
    print(f"\nWinner      : {summary['best_model']}")
    print(f"Best params : {summary['best_params']}")
    print(f"Best CV F1  : {summary['best_cv_f1']}  (baseline F1 was 0.0)")
    print(f"Total fits  : {summary['total_fits']} "
          f"({summary['n_candidates']} settings x {CV_FOLDS} folds)")
    print(f"Time        : {summary['search_seconds']}s")
    print(f"\nSaved: reports/cv_results.csv, reports/train_summary.json, "
          f"{MODEL_PATH.relative_to(MODEL_PATH.parent.parent)}")


if __name__ == "__main__":
    main()
