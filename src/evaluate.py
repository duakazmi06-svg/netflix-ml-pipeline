"""Stage 4: evaluate the saved Pipeline on the held-out TEST set, once.

What this file does, in order:
  1. load the saved Pipeline (preprocessing + model) with joblib
  2. load the TEST rows from the saved split (same rows for everyone)
  3. predict on the test set ONE time (nothing is tuned after this)
  4. save a classification report, a confusion matrix plot and the metrics
  5. compare with the CV score from training (the CV-vs-test gap)
     and with the "always not high" baseline

Usage:
    python -m src.evaluate
"""
from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")   # draw to a file, no window needed
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score,
                             precision_score, recall_score)

from src.config import MODEL_PATH, REPORTS_DIR, SPLIT_DIR
from src.dataset import load_split

CLASS_NAMES = ["not high", "high"]


def evaluate(model, X_test, y_test) -> dict:
    """Score a fitted pipeline on the test set. Called once."""
    pred = model.predict(X_test)
    return {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "pred": pred,
    }


def main() -> None:
    if not MODEL_PATH.exists():
        raise SystemExit("No saved model. Run:  python -m src.train")
    if not (SPLIT_DIR / "test.csv").exists():
        raise SystemExit("No split found. Run:  python -m src.dataset")

    model = joblib.load(MODEL_PATH)
    X_train, X_test, y_train, y_test = load_split()

    # ---- the one and only look at the test set
    res = evaluate(model, X_test, y_test)
    pred = res.pop("pred")

    report_text = classification_report(y_test, pred, target_names=CLASS_NAMES)
    print(f"Test rows: {len(y_test)} | 'high' share: {y_test.mean():.1%}\n")
    print(report_text)

    # ---- confusion matrix plot
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=CLASS_NAMES, cmap="Blues", ax=ax)
    ax.set_title(f"{type(model.named_steps['model']).__name__}: test set")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ---- baseline on the same test rows (for comparison only)
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    base_pred = dummy.predict(X_test)
    baseline = {"accuracy": round(accuracy_score(y_test, base_pred), 4),
                "f1": round(f1_score(y_test, base_pred, zero_division=0), 4)}

    # ---- CV-vs-test gap, read from Khadija's train_summary.json
    summary = json.loads((REPORTS_DIR / "train_summary.json").read_text())
    cv_f1 = summary["best_cv_f1"]
    gap = round(cv_f1 - res["f1"], 4)

    results = {
        "model": summary["best_model"],
        "best_params": summary["best_params"],
        "cv_f1": cv_f1,
        "test": res,
        "gap_cv_minus_test_f1": gap,
        "baseline_test": baseline,
        "confusion_matrix": {
            "labels": CLASS_NAMES,
            "matrix": [[int(((y_test == a) & (pred == b)).sum()) for b in (0, 1)]
                       for a in (0, 1)],
        },
    }
    (REPORTS_DIR / "test_results.json").write_text(json.dumps(results, indent=2))
    (REPORTS_DIR / "classification_report.txt").write_text(report_text)

    print(f"CV F1   : {cv_f1}")
    print(f"Test F1 : {res['f1']}")
    print(f"Gap     : {gap}  (CV - test; small = the model generalises)")
    print(f"Baseline: accuracy {baseline['accuracy']}, F1 {baseline['f1']}")
    print("\nSaved: reports/test_results.json, reports/classification_report.txt, "
          "reports/confusion_matrix.png")


if __name__ == "__main__":
    main()
