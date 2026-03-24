import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

from src.train import (
    build_models,
    build_param_grids,
    tune_model,
    evaluate_on_val,
    select_best_model,
    save_model,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def cfg():
    return {
        "model": {
            "random_state": 42,
            "cv_folds": 3,
            "scoring_metric": "roc_auc",
            "n_iter": 3,
            "output_dir": "/tmp/test_models",
        }
    }


@pytest.fixture
def binary_dataset():
    rng = np.random.default_rng(42)
    X = rng.standard_normal((300, 10))
    # create a somewhat separable binary target
    y = (X[:, 0] + X[:, 1] + rng.standard_normal(300) * 0.5 > 0).astype(int)
    split = 240
    return X[:split], X[split:], y[:split], y[split:]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_build_models_returns_three(cfg):
    models = build_models(cfg)
    assert set(models.keys()) == {"logistic_regression", "random_forest", "xgboost"}


def test_build_param_grids_keys():
    grids = build_param_grids()
    assert set(grids.keys()) == {"logistic_regression", "random_forest", "xgboost"}
    for name, grid in grids.items():
        assert isinstance(grid, dict), f"{name} grid should be a dict"
        assert len(grid) > 0


def test_tune_model_returns_fitted_model(cfg, binary_dataset):
    X_train, _, y_train, _ = binary_dataset
    models = build_models(cfg)
    grids = build_param_grids()

    best_model, cv_auc, best_params = tune_model(
        "logistic_regression",
        models["logistic_regression"],
        grids["logistic_regression"],
        X_train,
        y_train,
        cfg,
    )
    assert hasattr(best_model, "predict_proba")
    assert 0.0 <= cv_auc <= 1.0
    assert isinstance(best_params, dict)


def test_evaluate_on_val_returns_auc(cfg, binary_dataset):
    X_train, X_val, y_train, y_val = binary_dataset
    models = build_models(cfg)
    grids = build_param_grids()

    best_model, _, _ = tune_model(
        "logistic_regression",
        models["logistic_regression"],
        grids["logistic_regression"],
        X_train,
        y_train,
        cfg,
    )
    auc = evaluate_on_val(best_model, X_val, y_val, "logistic_regression")
    assert 0.0 <= auc <= 1.0


def test_select_best_model_picks_highest_val_auc(cfg, binary_dataset):
    X_train, X_val, y_train, y_val = binary_dataset
    models = build_models(cfg)
    grids = build_param_grids()
    results = {}

    for name, model in models.items():
        best_model, cv_auc, best_params = tune_model(
            name, model, grids[name], X_train, y_train, cfg
        )
        val_auc = evaluate_on_val(best_model, X_val, y_val, name)
        results[name] = {"model": best_model, "cv_auc": cv_auc, "val_auc": val_auc, "best_params": best_params}

    best_name, best_model = select_best_model(results)
    expected_best = max(results, key=lambda k: results[k]["val_auc"])
    assert best_name == expected_best
    assert hasattr(best_model, "predict_proba")


def test_save_model_creates_file(cfg, binary_dataset):
    X_train, _, y_train, _ = binary_dataset
    models = build_models(cfg)
    models["logistic_regression"].fit(X_train, y_train)

    path = save_model(
        models["logistic_regression"],
        "logistic_regression",
        output_dir="/tmp/test_models",
    )
    assert os.path.exists(path)
    os.remove(path)


def test_all_models_above_chance(cfg, binary_dataset):
    X_train, X_val, y_train, y_val = binary_dataset
    models = build_models(cfg)
    grids = build_param_grids()

    for name, model in models.items():
        best_model, _, _ = tune_model(name, model, grids[name], X_train, y_train, cfg)
        auc = evaluate_on_val(best_model, X_val, y_val, name)
        assert auc > 0.5, f"{name} should perform above random chance (AUC > 0.5)"
