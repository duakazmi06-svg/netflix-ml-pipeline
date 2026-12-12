"""Tests for src/train.py (Person 3). They need no data and run in a second."""
from src.config import CV_FOLDS
from src.train import make_param_grid, make_pipeline, make_search


def test_pipeline_step_names():
    # predict.py reads named_steps['model'], so these names must not change.
    assert [name for name, _ in make_pipeline().steps] == ["preprocess", "model"]


def test_grid_params_point_at_the_model_step():
    for grid in make_param_grid():
        for key in grid:
            assert key == "model" or key.startswith("model__")


def test_two_models_are_compared():
    names = {type(g["model"][0]).__name__ for g in make_param_grid()}
    assert names == {"LogisticRegression", "RandomForestClassifier"}


def test_search_uses_5_fold_f1():
    search = make_search()
    assert search.scoring == "f1"
    assert search.cv.get_n_splits() == CV_FOLDS == 5
