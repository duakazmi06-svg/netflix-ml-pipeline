# Netflix Content Intelligence: ML Pipeline (Project 2)

**Programming for AI, Project 2: scikit-learn ML Pipeline.** An end-to-end scikit-learn `Pipeline` combining preprocessing and a model, tuned with cross-validated hyperparameter search and evaluated once on a held-out test set.

It extends [Project 1](https://github.com/duakazmi06-svg/netflix-content-intelligence): `data/titles_clean.csv` is that pipeline's cleaned output (1,809 Netflix titles from the TMDB API).

## The problem

**Can we predict whether a Netflix title is highly rated from its metadata?**

| | |
|---|---|
| Target | `is_high_rated` = 1 if `vote_average >= 8.0` |
| Task | Binary classification |
| Rows | 1,703 titles with at least 20 votes (fewer votes give unreliable ratings) |
| Class balance | 1,347 not high (79.1%) · 356 high (20.9%): **imbalanced** |
| Features | runtime, release year, log vote count, log popularity, type, language, main country, 21 genre flags |
| Not used | `vote_average`, `rating_tier`: the target is built from them (leakage) |
| Split | 80% train (1,362) / 20% test (341), stratified, `random_state=42` |
| Baseline | Always "not high": **accuracy 0.791, F1 0.0** |

The baseline shows why accuracy is the wrong metric here: a model that never finds a single highly rated title still scores 79% accuracy. We use **F1** for the positive class instead.

## Team

| Member | Owns | Rubric mark |
|---|---|---|
| Dua Raza Kazmi | `src/config.py`, `src/dataset.py`, `src/predict.py`, README, requirements | Problem and data split · Saved model |
| Ibtihaal | `src/preprocess.py` (ColumnTransformer) + leakage test | Preprocessing in the Pipeline |
| Khadija Anwar | `src/train.py` (Pipeline + GridSearchCV) | Cross-validated search |
| Amna Waseem | `src/evaluate.py` + Predict tab in the app | Held-out test evaluation |

Shared settings (target, features, seed, paths) live in **`src/config.py`**. Change them only after telling the group.

## Setup

```bash
git clone https://github.com/duakazmi06-svg/netflix-ml-pipeline.git
cd netflix-ml-pipeline
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

```bash
python -m src.dataset      # build target + features, split, baseline -> data/split/
python -m pytest -q        # tests
```

Then train, evaluate and open the app:

    python -m src.train        # cross-validated search -> models/, reports/
    python -m src.evaluate     # one-time test evaluation -> reports/
    streamlit run app.py       # dashboard with the Predict tab

### Predicting a new title (after `src.train` has saved the model)

```bash
python -m src.predict                                   # example: Korean drama series
python -m src.predict --media-type movie --language en --country US \
    --runtime 120 --year 2024 --votes 900 --popularity 45 --genres "Action,Thriller"
```

`src.predict` reloads the whole saved Pipeline from `models/best_pipeline.joblib` with joblib, so a new title needs only its raw values: imputing, scaling and one-hot encoding happen inside the Pipeline exactly as in training.

### Evaluation on the held-out test set

The test set is used **once**, after the model was chosen by cross-validation.

| | F1 (high) | Accuracy |
|---|---|---|
| Baseline (always "not high") | 0.00 | 0.792 |
| Cross-validation (best model) | 0.652 | |
| **Test set** | **0.614** | **0.801** |

- Best model: RandomForestClassifier (`max_depth=10`, `n_estimators=100`).
- CV-vs-test gap: 0.652 - 0.614 = **0.038**. A small gap means the model generalises to unseen titles.
- Test precision 0.51, recall 0.76: the model finds most highly rated titles (54 of 71) but also flags 51 titles that are not high.
- Confusion matrix: `reports/confusion_matrix.png`.
  
### Reproducibility

- **Seeds:** `RANDOM_STATE = 42` (in `src/config.py`) fixes the train/test split, the CV folds and the Random Forest, so every run gives the same numbers.
- **requirements.txt** lists the libraries; the saved model must be loaded with the same scikit-learn version it was trained with (`pip install -r requirements.txt`).

## Structure

```
netflix-ml-pipeline/
├── app.py                    # Streamlit dashboard (Project 1) + Predict tab
├── palette.py                # dashboard colours
├── netflix_analysis.db       # Project 1 database used by the dashboard
├── data/
│   ├── titles_clean.csv      # Project 1 output (input here)
│   └── split/                # train.csv, test.csv (same rows for everyone)
├── src/
│   ├── config.py             # shared contract: target, features, seed
│   ├── dataset.py            # stage 1: target, features, split, baseline
│   ├── preprocess.py         # stage 2: ColumnTransformer
│   ├── train.py              # stage 3: Pipeline + GridSearchCV
│   ├── evaluate.py           # stage 4: one-time test evaluation          
│   ├── predict.py            # stage 5: reload pipeline, predict a new title
│   └── predict_tab.py        # Predict tab used by app.py
├── models/                   # saved pipeline (joblib)
├── reports/                  # CV results, confusion matrix, metrics
├── notebooks/
├── tests/
└── requirements.txt
```
