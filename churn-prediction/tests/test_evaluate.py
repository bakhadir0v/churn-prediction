import pytest
import json
import numpy as np
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

from src.evaluate import (
    compute_metrics,
    find_optimal_threshold,
    build_pr_curve_data,
    build_roc_curve_data,
    save_report,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def binary_dataset():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((400, 8))
    y = (X[:, 0] + X[:, 1] + rng.standard_normal(400) * 0.5 > 0).astype(int)
    return X, y


@pytest.fixture
def fitted_model(binary_dataset):
    from sklearn.linear_model import LogisticRegression
    X, y = binary_dataset
    model = LogisticRegression(max_iter=500, random_state=42)
    model.fit(X, y)
    return model


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_compute_metrics_keys(fitted_model, binary_dataset):
    X, y = binary_dataset
    metrics = compute_metrics(fitted_model, X, y, threshold=0.5)
    expected_keys = {"auc_roc", "precision", "recall", "f1", "threshold",
                     "true_positives", "false_positives", "true_negatives", "false_negatives"}
    assert expected_keys == set(metrics.keys())


def test_compute_metrics_ranges(fitted_model, binary_dataset):
    X, y = binary_dataset
    metrics = compute_metrics(fitted_model, X, y, threshold=0.5)
    for key in ("auc_roc", "precision", "recall", "f1"):
        assert 0.0 <= metrics[key] <= 1.0, f"{key} out of range"


def test_compute_metrics_confusion_matrix_sums(fitted_model, binary_dataset):
    X, y = binary_dataset
    metrics = compute_metrics(fitted_model, X, y, threshold=0.5)
    total = (metrics["true_positives"] + metrics["false_positives"] +
             metrics["true_negatives"] + metrics["false_negatives"])
    assert total == len(y)


def test_compute_metrics_custom_threshold(fitted_model, binary_dataset):
    X, y = binary_dataset
    # high threshold → more false negatives, lower recall
    m_high = compute_metrics(fitted_model, X, y, threshold=0.9)
    m_low  = compute_metrics(fitted_model, X, y, threshold=0.1)
    assert m_high["recall"] <= m_low["recall"]


def test_find_optimal_threshold_f1(fitted_model, binary_dataset):
    X, y = binary_dataset
    t = find_optimal_threshold(fitted_model, X, y, strategy="f1")
    assert 0.0 < t < 1.0


def test_find_optimal_threshold_recall(fitted_model, binary_dataset):
    X, y = binary_dataset
    t = find_optimal_threshold(fitted_model, X, y, strategy="recall")
    assert 0.0 < t < 1.0


def test_find_optimal_threshold_invalid_strategy(fitted_model, binary_dataset):
    X, y = binary_dataset
    with pytest.raises(ValueError):
        find_optimal_threshold(fitted_model, X, y, strategy="invalid")


def test_build_pr_curve_data_structure(fitted_model, binary_dataset):
    X, y = binary_dataset
    data = build_pr_curve_data(fitted_model, X, y)
    assert set(data.keys()) == {"precisions", "recalls", "thresholds"}
    assert len(data["precisions"]) == len(data["recalls"])
    assert len(data["thresholds"]) == len(data["precisions"]) - 1


def test_build_roc_curve_data_structure(fitted_model, binary_dataset):
    X, y = binary_dataset
    data = build_roc_curve_data(fitted_model, X, y)
    assert set(data.keys()) == {"fpr", "tpr", "thresholds"}
    assert len(data["fpr"]) == len(data["tpr"])


def test_save_report_creates_json(tmp_path):
    report = {
        "best_model": "xgboost",
        "optimal_threshold": 0.42,
        "all_models_test_metrics": {},
    }
    path = save_report(report, output_dir=str(tmp_path))
    assert os.path.exists(path)
    with open(path) as f:
        loaded = json.load(f)
    assert loaded["best_model"] == "xgboost"
    assert loaded["optimal_threshold"] == 0.42
