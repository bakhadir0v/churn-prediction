import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.preprocess import (
    drop_unused_columns,
    handle_missing_values,
    engineer_features,
    encode_categoricals,
    scale_numericals,
    split_data,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_df():
    np.random.seed(42)
    n = 200
    return pd.DataFrame({
        "customer_id": [f"C{i}" for i in range(n)],
        "tenure": np.random.randint(1, 72, n),
        "monthly_charges": np.random.uniform(20, 120, n),
        "total_charges": np.random.uniform(100, 8000, n),
        "num_products": np.random.randint(1, 5, n),
        "num_support_calls": np.random.randint(0, 10, n),
        "gender": np.random.choice(["Male", "Female"], n),
        "contract_type": np.random.choice(["Month-to-month", "One year", "Two year"], n),
        "payment_method": np.random.choice(["Credit card", "Bank transfer", "Electronic check"], n),
        "internet_service": np.random.choice(["DSL", "Fiber optic", "No"], n),
        "churn": np.random.randint(0, 2, n),
    })


@pytest.fixture
def cfg():
    return {
        "preprocessing": {
            "target_column": "churn",
            "drop_columns": ["customer_id"],
            "numerical_columns": ["tenure", "monthly_charges", "total_charges", "num_products", "num_support_calls"],
            "categorical_columns": ["gender", "contract_type", "payment_method", "internet_service"],
            "tenure_bins": [0, 12, 24, 48, 72],
            "tenure_labels": ["0-12mo", "12-24mo", "24-48mo", "48-72mo"],
            "missing_strategy": {"numerical": "median", "categorical": "mode"},
        },
        "data": {
            "test_size": 0.15,
            "val_size": 0.15,
            "random_state": 42,
        },
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_drop_unused_columns(sample_df):
    result = drop_unused_columns(sample_df, ["customer_id"])
    assert "customer_id" not in result.columns
    assert len(result.columns) == len(sample_df.columns) - 1


def test_drop_unused_columns_missing_col(sample_df):
    # should not raise if column doesn't exist
    result = drop_unused_columns(sample_df, ["nonexistent_col"])
    assert result.shape == sample_df.shape


def test_handle_missing_values_numerical(sample_df, cfg):
    df = sample_df.copy()
    df.loc[0:5, "tenure"] = np.nan
    result = handle_missing_values(
        df,
        cfg["preprocessing"]["numerical_columns"],
        cfg["preprocessing"]["categorical_columns"],
        cfg["preprocessing"]["missing_strategy"],
    )
    assert result["tenure"].isnull().sum() == 0


def test_handle_missing_values_categorical(sample_df, cfg):
    df = sample_df.copy()
    df.loc[0:5, "gender"] = np.nan
    result = handle_missing_values(
        df,
        cfg["preprocessing"]["numerical_columns"],
        cfg["preprocessing"]["categorical_columns"],
        cfg["preprocessing"]["missing_strategy"],
    )
    assert result["gender"].isnull().sum() == 0


def test_engineer_features_creates_columns(sample_df, cfg):
    result = engineer_features(sample_df, cfg)
    assert "tenure_group" in result.columns
    assert "avg_monthly_spend" in result.columns
    assert "support_call_rate" in result.columns


def test_engineer_features_no_division_by_zero(sample_df, cfg):
    df = sample_df.copy()
    df.loc[0, "tenure"] = 0
    result = engineer_features(df, cfg)
    assert not result["avg_monthly_spend"].isnull().any()
    assert not result["support_call_rate"].isnull().any()


def test_encode_categoricals_are_numeric(sample_df, cfg):
    result = encode_categoricals(sample_df, cfg["preprocessing"]["categorical_columns"])
    for col in cfg["preprocessing"]["categorical_columns"]:
        assert pd.api.types.is_numeric_dtype(result[col]), f"{col} should be numeric after encoding"


def test_scale_numericals_mean_near_zero(sample_df, cfg):
    result, scaler = scale_numericals(sample_df, cfg["preprocessing"]["numerical_columns"])
    for col in cfg["preprocessing"]["numerical_columns"]:
        assert abs(result[col].mean()) < 1e-9, f"{col} mean should be ~0 after scaling"


def test_split_data_sizes(sample_df, cfg):
    pre = cfg["preprocessing"]
    data = cfg["data"]
    df = drop_unused_columns(sample_df, pre["drop_columns"])
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        df,
        target=pre["target_column"],
        test_size=data["test_size"],
        val_size=data["val_size"],
        random_state=data["random_state"],
    )
    total = len(X_train) + len(X_val) + len(X_test)
    assert total == len(df)
    assert len(X_test) == pytest.approx(len(df) * data["test_size"], abs=2)


def test_split_data_no_target_leakage(sample_df, cfg):
    pre = cfg["preprocessing"]
    data = cfg["data"]
    df = drop_unused_columns(sample_df, pre["drop_columns"])
    X_train, X_val, X_test, _, _, _ = split_data(
        df,
        target=pre["target_column"],
        test_size=data["test_size"],
        val_size=data["val_size"],
        random_state=data["random_state"],
    )
    assert pre["target_column"] not in X_train.columns
    assert pre["target_column"] not in X_test.columns
